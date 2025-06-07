# 🎙️ PodGen - AI Podcast Generator

A command-line tool that converts two-speaker podcast scripts into professionally sounding podcast audio files using high-quality Text-to-Speech (TTS) technology.

## Features

- **High-Quality TTS**: Supports ElevenLabs, Coqui TTS, Bark, and System TTS for natural-sounding voices
- **Multi-Speaker Support**: Automatic voice mapping for different speakers
- **Professional Audio**: Intro/outro music, background music, and audio normalization
- **Realistic Pacing**: Natural pauses between sentences and speaker transitions
- **Flexible Output**: MP3/WAV export with optional segment splitting
- **Easy CLI**: Simple command-line interface with sensible defaults

## Installation

### Prerequisites

1. **Python 3.8+** required
2. **FFmpeg** for audio processing:

   ```bash
   # macOS
   brew install ffmpeg

   # Ubuntu/Debian
   sudo apt update && sudo apt install ffmpeg

   # Windows
   # Download from https://ffmpeg.org/download.html
   ```

### Install PodGen

#### Option 1: Using uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/sandeepkv93/podgen.git
cd podgen

# Create virtual environment and install dependencies
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Or install in development mode with dev dependencies
uv sync --extra dev
```

#### Option 2: Using pip

```bash
# Clone the repository
git clone https://github.com/sandeepkv93/podgen.git
cd podgen

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### TTS Provider Setup

#### System TTS (Free - macOS/Windows/Linux)

No setup required! Uses your system's built-in text-to-speech engine.
- **macOS**: Uses the `say` command with voices like Alex, Samantha, etc.
- **Windows**: Uses SAPI voices
- **Linux**: Uses espeak or festival

#### ElevenLabs (Premium - Recommended for Quality)

1. Sign up at [ElevenLabs](https://elevenlabs.io/)
2. Get your API key from the dashboard
3. Set environment variable:
   ```bash
   export ELEVENLABS_API_KEY="your-api-key-here"
   ```

#### Coqui TTS (Open Source)

```bash
pip install TTS
```

#### Bark (Open Source)

```bash
pip install git+https://github.com/suno-ai/bark.git
```

## Quick Start

### 1. Create a Script File

Create a text file with your podcast script:

```txt
Episode Title: The Future of AI
Intro Music: intro.mp3

Alex: Welcome back to "Tech Talk Today". I'm Alex, and today we're diving deep into artificial intelligence.

Ben: Hey everyone! Ben here. Alex, AI is everywhere these days. What's really driving this revolution?

Segment 1: The Current State of AI

Alex: Well Ben, I think we're seeing three major factors...

Ben: That's fascinating! And what about the challenges we're facing?
```

### 2. Generate Your Podcast

```bash
# Basic usage with default voices (uses system TTS by default)
uv run python cli.py --script my_script.txt --out podcast.mp3

# Or without uv
python cli.py --script my_script.txt --out podcast.mp3

# Specify custom voices for speakers
uv run python cli.py --script my_script.txt --out podcast.mp3 \
                     --speaker-map "Alex=elevenlabs:adam,Ben=system:samantha"

# Add intro and outro music
uv run python cli.py --script my_script.txt --out podcast.mp3 \
                     --intro-music intro.mp3 --outro-music outro.mp3 \
                     --speaker-map "Alex=elevenlabs:adam,Ben=bark:announcer"
```

## Usage

### Command Line Options

```bash
podgen [OPTIONS]

Options:
  -s, --script PATH           Path to the podcast script file [required]
  -o, --out PATH             Path to output audio file [required]
  -m, --speaker-map TEXT     Speaker to voice mapping
  --intro-music PATH         Path to intro music file (mp3/wav)
  --outro-music PATH         Path to outro music file (mp3/wav)
  --background-music PATH    Path to background music file (mp3/wav)
  --segment-split            Generate separate files for each segment
  --speed FLOAT              Speech rate adjustment (1.0 = normal)
  --pause-scale FLOAT        Scale pause durations
  --preview-voices           Preview available voices for each provider
  --export-json PATH         Export parsed script as JSON
  -v, --verbose              Verbose output
  --help                     Show this message and exit
```

### Script Format

Your script should follow this format:

```txt
Episode Title: Your Episode Title (optional)
Intro Music: path/to/intro.mp3 (optional)
Outro Music: path/to/outro.mp3 (optional)

Speaker1: Dialog text here...

Speaker2: Response text here...

Segment 1: Topic Name (optional segment headers)

Speaker1: More dialog...
```

**Key Points:**

- Speaker names should be followed by a colon and space
- Segment headers are optional but help organize content
- Metadata lines (Episode Title, Intro Music, etc.) are optional

### Voice Mapping

Map speakers to specific TTS voices using the `--speaker-map` option:

```bash
# Format: "SpeakerName=provider:voice_id"
--speaker-map "Alex=elevenlabs:adam,Ben=coqui:en_us_001,Sarah=bark:woman_1"
```

**Available Providers:**

- `system`: alex, samantha, tom, karen, fred (macOS), plus Windows/Linux system voices
- `elevenlabs`: adam, antoni, arnold, bella, domi, elli, josh, rachel, sam
- `coqui`: en_us_001, en_us_002, jenny, male_01, female_01
- `bark`: announcer, storyteller, person_a, person_b, woman_1, man_1, old_man

### Preview Available Voices

```bash
uv run python cli.py --preview-voices
# Or: python cli.py --preview-voices
```

This will show all available TTS providers and their voices.

## Examples

### Basic Podcast Generation

```bash
# Using system TTS (free)
uv run python cli.py -s interview.txt -o interview_podcast.mp3 \
                     -m "Host=system:alex,Guest=system:samantha"

# Using premium voices
uv run python cli.py -s interview.txt -o interview_podcast.mp3 \
                     -m "Host=elevenlabs:adam,Guest=elevenlabs:bella"
```

### Professional Production

```bash
uv run python cli.py -s script.txt -o professional_podcast.mp3 \
                     --intro-music assets/intro.mp3 \
                     --outro-music assets/outro.mp3 \
                     --background-music assets/ambient.mp3 \
                     --speaker-map "Alex=elevenlabs:adam,Ben=bark:announcer" \
                     --speed 1.05 \
                     --segment-split \
                     --verbose
```

### Export Script Analysis

```bash
uv run python cli.py -s script.txt -o podcast.mp3 \
                     --export-json script_analysis.json \
                     --verbose
```

## Advanced Features

### Custom Timing

- `--speed`: Adjust speech rate (0.8 = slower, 1.2 = faster)
- `--pause-scale`: Scale all pauses (0.5 = shorter pauses, 2.0 = longer pauses)

### Segment Splitting

Use `--segment-split` to generate individual audio files for each segment, useful for:

- Editing individual sections
- Social media clips
- Chapter markers

### Background Music

Background music will be automatically:

- Reduced in volume to not overpower speech
- Looped to match podcast duration
- Faded in/out appropriately

## Troubleshooting

### Common Issues

1. **"ElevenLabs API key not configured"**

   ```bash
   export ELEVENLABS_API_KEY="your-key-here"
   ```

2. **"FFmpeg not found"**

   - Install FFmpeg for your system (see installation section)

3. **"TTS provider not available"**

   - Check provider-specific installation requirements
   - Use `--preview-voices` to see available providers

4. **Poor audio quality**
   - Use ElevenLabs for highest quality (requires API key)
   - Ensure input script has proper punctuation for natural pauses

### Performance Tips

- **System TTS**: Fastest generation, free, good quality (local)
- **ElevenLabs**: Fast generation, highest quality (cloud-based, requires API key)
- **Coqui TTS**: Good quality, runs locally, moderate speed
- **Bark**: Very expressive, runs locally, slower generation

## Development & Testing

### Running Tests

```bash
# Using UV (recommended)
uv run pytest

# Or with pip
pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/test_audio_mixer.py
```

### Test Coverage

The project has **191 comprehensive tests** covering:
- All TTS providers (ElevenLabs, Coqui, Bark, System)
- Audio processing pipeline (mixing, normalization, segments)
- CLI interface and configuration
- Script parsing and error handling
- Edge cases and error scenarios

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable (`tests/` directory)
5. Run the test suite: `uv run pytest`
6. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [ElevenLabs](https://elevenlabs.io/) for high-quality TTS API
- [Coqui TTS](https://github.com/coqui-ai/TTS) for open-source TTS
- [Bark](https://github.com/suno-ai/bark) for expressive voice synthesis
- [Pydub](https://github.com/jiaaro/pydub) for audio processing
- System TTS providers (macOS `say`, Windows SAPI, Linux espeak) for accessible voice synthesis
