"""Shared pytest fixtures and synthetic pure-NumPy/soundfile audio helpers for PodGen v2.0."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

PODGEN_ENV_VARS: tuple[str, ...] = (
    "PODGEN_PROVIDER",
    "PODGEN_MODEL",
    "PODGEN_DEVICE",
    "PODGEN_DTYPE",
    "PODGEN_LANGUAGE",
    "PODGEN_SPEED",
    "PODGEN_PAUSE_SCALE",
    "PODGEN_TARGET_LUFS",
    "PODGEN_NUM_STEP",
    "PODGEN_JOBS",
    "PODGEN_CACHE_DIR",
    "DEFAULT_SPEECH_RATE",
    "DEFAULT_PAUSE_SCALE",
)


def make_sine_wav(
    path: Path,
    *,
    duration_s: float = 1.0,
    freq_hz: float = 440.0,
    sample_rate: int = 24000,
    channels: int = 1,
    amplitude: float = 0.25,
) -> Path:
    """Write a deterministic sine-wave PCM_16 WAV file via numpy + soundfile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = round(duration_s * sample_rate)
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    if channels == 1:
        audio: NDArray[np.float32] = mono
    else:
        audio = np.tile(mono[:, np.newaxis], (1, channels))
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
    return path


def make_silence_wav(
    path: Path,
    *,
    duration_s: float = 0.5,
    sample_rate: int = 24000,
    channels: int = 1,
) -> Path:
    """Write a pure-silence PCM_16 WAV file via numpy + soundfile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = round(duration_s * sample_rate)
    shape: tuple[int, ...] = (num_frames,) if channels == 1 else (num_frames, channels)
    audio = np.zeros(shape, dtype=np.float32)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
    return path


def make_speech_envelope_array(
    *,
    duration_s: float = 2.0,
    f0_hz: float = 160.0,
    sample_rate: int = 24000,
    channels: int = 1,
    rms_dbfs: float = -20.0,
) -> NDArray[np.float32]:
    """Generate a deterministic formant-modulated synthetic speech waveform (float32)."""
    num_frames = max(1, round(duration_s * sample_rate))
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)

    # Harmonic glottal source with syllable-rate amplitude envelope (~4 Hz).
    f0_contour = f0_hz * (1.0 + 0.06 * np.sin(2.0 * np.pi * 1.2 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / float(sample_rate)
    carrier = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.10 * np.sin(5.0 * phase)
    )
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 4.0 * t)
    signal = carrier * envelope

    rms = float(np.sqrt(np.mean(signal**2)))
    if rms > 0.0:
        target_rms = 10.0 ** (rms_dbfs / 20.0)
        signal = signal * (target_rms / rms)

    mono = np.clip(signal, -0.99, 0.99).astype(np.float32)
    if channels == 1:
        return mono[:, np.newaxis]
    return np.tile(mono[:, np.newaxis], (1, channels))


@pytest.fixture
def repo_root() -> Path:
    """Return the absolute path to the repository root."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_wav_file(tmp_path: Path) -> Path:
    """Create a 1.0 s 24 kHz mono synthetic WAV file in tmp_path."""
    return make_sine_wav(
        tmp_path / "sample_mono.wav", duration_s=1.0, sample_rate=24000, channels=1
    )


@pytest.fixture
def sample_stereo_wav_file(tmp_path: Path) -> Path:
    """Create a 1.0 s 44.1 kHz stereo synthetic WAV file in tmp_path."""
    return make_sine_wav(
        tmp_path / "sample_stereo.wav",
        duration_s=1.0,
        freq_hz=330.0,
        sample_rate=44100,
        channels=2,
    )


@pytest.fixture
def clean_podgen_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all PODGEN_* and deprecated env vars for hermetic config tests."""
    for key in PODGEN_ENV_VARS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def sample_plain_script_text() -> str:
    """Clean 2-speaker, 2-chapter plain-text script with zero external asset dependencies."""
    return (
        "Episode Title: Clean Test Episode: Part One\n"
        "Show: Systems Weekly\n"
        "Author: Jane Host\n"
        "# Optional music commented out\n"
        "\n"
        "Alex: Welcome to Systems Weekly, where we explore reliable audio engineering.\n"
        "Ben: Glad to be here! Let's jump right into the fundamentals.\n"
        "\n"
        "@chapter Core Concepts\n"
        "Alex: First, deterministic audio pipelines make every stage easy to verify.\n"
        "@pause 0.75s\n"
        "Ben: Agreed, and strict script parsing catches mistakes before synthesis.\n"
        "\n"
        "Segment 2: Wrapping Up\n"
        "Alex: Thanks for listening to our short sample episode!\n"
    )


@pytest.fixture
def sample_frontmatter_script_text() -> str:
    """Frontmatter + voices + directives + multi-line dialogue script (no external files)."""
    return (
        "---\n"
        'title: "Frontmatter Episode"\n'
        'show: "PodGen Radio"\n'
        'author: "Sandeep"\n'
        'language: "en"\n'
        "date: 2026-12-11\n"
        "target_lufs: -16.0\n"
        "speed: 1.05\n"
        "pause_scale: 1.2\n"
        "denoise: false\n"
        "voices:\n"
        "  Alex:\n"
        "    mode: design\n"
        "    preset: host_male\n"
        "  Ben:\n"
        "    mode: design\n"
        '    instruct: "male, middle-aged, low pitch, british accent"\n'
        "    denoise: true\n"
        "---\n"
        "@chapter Intro\n"
        "Alex: Welcome back to PodGen Radio.\n"
        "  Note: this indented line stays attached to Alex.\n"
        "Here is the key point: unindented prose with a colon also stays attached.\n"
        "\n"
        "@speed 1.25\n"
        "@lang es\n"
        "Ben: Hola amigos, bienvenidos al episodio de hoy.\n"
        "@speed reset\n"
        "@lang reset\n"
        "@pause 500ms\n"
        "Alex: Back to normal speed and language!\n"
    )
