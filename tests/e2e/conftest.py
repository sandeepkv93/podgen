"""Opaque-box E2E test harness, synthetic audio builders, and independent signal verifiers."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml
from numpy.typing import NDArray
from scipy import signal

PODGEN_BIN: Path = Path(sys.executable).parent / "podgen"

_SYSTEM_FFMPEG: str | None = shutil.which("ffmpeg")
_SYSTEM_FFPROBE: str | None = shutil.which("ffprobe")

_STRIPPED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "DEFAULT_SPEECH_RATE",
        "DEFAULT_PAUSE_SCALE",
        "ELEVENLABS_API_KEY",
        "HF_ENDPOINT",
    }
)


@dataclass(frozen=True)
class CLIResult:
    """Result from invoking the podgen CLI or an isolated Python interpreter."""

    returncode: int
    stdout: str
    stderr: str
    args: list[str]
    elapsed_s: float

    @property
    def combined(self) -> str:
        """Combined stdout and stderr text."""
        if self.stdout and self.stderr:
            sep = "" if self.stdout.endswith("\n") else "\n"
            return f"{self.stdout}{sep}{self.stderr}"
        return self.stdout or self.stderr

    def assert_ok(self) -> CLIResult:
        """Assert zero exit status with detailed diagnostics on failure."""
        if self.returncode != 0:
            raise AssertionError(
                f"Command failed (exit={self.returncode}, elapsed={self.elapsed_s:.2f}s): "
                f"{self.args}\n--- STDOUT ---\n{self.stdout}\n--- STDERR ---\n{self.stderr}"
            )
        return self


def build_clean_env(
    env_overrides: Mapping[str, str] | None = None,
    *,
    scrub_ffmpeg: bool = False,
    safe_bin_dir: Path | None = None,
) -> dict[str, str]:
    """Build a hermetic environment stripping PODGEN_* and legacy variables.

    When ``scrub_ffmpeg=True``, creates a restricted PATH directory containing
    symlinks ONLY to ``sys.executable`` (``python``, ``python3``) and ``PODGEN_BIN``
    (``podgen``), hiding system ``ffmpeg`` and ``ffprobe``.
    """
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        if key.startswith("PODGEN_") or key in _STRIPPED_ENV_KEYS:
            continue
        env[key] = val

    if scrub_ffmpeg:
        if safe_bin_dir is None:
            raise ValueError("safe_bin_dir must be provided when scrub_ffmpeg=True.")
        safe_bin_dir.mkdir(parents=True, exist_ok=True)
        targets = {
            "python": Path(sys.executable),
            "python3": Path(sys.executable),
            "podgen": PODGEN_BIN,
        }
        for name, target in targets.items():
            link_path = safe_bin_dir / name
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(target)
        env["PATH"] = str(safe_bin_dir)
        assert shutil.which("ffmpeg", path=env["PATH"]) is None
        assert shutil.which("ffprobe", path=env["PATH"]) is None

    if env_overrides:
        for key, val in env_overrides.items():
            if scrub_ffmpeg and key == "PATH":
                continue
            env[key] = str(val)

    return env


@pytest.fixture(autouse=True)
def _skip_if_ffmpeg_unavailable(request: pytest.FixtureRequest) -> None:
    """Skip @pytest.mark.ffmpeg tests automatically when ffmpeg or ffprobe is missing."""
    if request.node.get_closest_marker("ffmpeg") is not None and (
        _SYSTEM_FFMPEG is None or _SYSTEM_FFPROBE is None
    ):
        pytest.skip("System ffmpeg and ffprobe binaries are required for this test.")


@pytest.fixture
def no_ffmpeg_env(tmp_path: Path) -> dict[str, str]:
    """Return a clean environment with system ffmpeg/ffprobe hidden from PATH."""
    return build_clean_env(scrub_ffmpeg=True, safe_bin_dir=tmp_path / "_no_ffmpeg_bin")


@pytest.fixture
def run_podgen(tmp_path: Path):
    """Fixture returning an isolated subprocess runner for the installed podgen CLI."""

    def _run(
        args: Sequence[str | Path],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        no_ffmpeg: bool = False,
        timeout: float = 60.0,
    ) -> CLIResult:
        cmd = [str(PODGEN_BIN), *[str(a) for a in args]]
        work_dir = cwd if cwd is not None else tmp_path
        final_env = build_clean_env(
            env,
            scrub_ffmpeg=no_ffmpeg,
            safe_bin_dir=(tmp_path / "_no_ffmpeg_bin") if no_ffmpeg else None,
        )
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=final_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return CLIResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            args=cmd,
            elapsed_s=time.monotonic() - t0,
        )

    return _run


@pytest.fixture
def run_python(tmp_path: Path):
    """Fixture returning a fresh Python interpreter runner for hermetic import/API tests."""

    def _run(
        code: str,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> CLIResult:
        cmd = [sys.executable, "-c", code]
        work_dir = cwd if cwd is not None else tmp_path
        final_env = build_clean_env(env)
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=final_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return CLIResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            args=cmd,
            elapsed_s=time.monotonic() - t0,
        )

    return _run


# ---------------------------------------------------------------------------
# Deterministic Synthetic Audio & Script Builders (Pure numpy + soundfile)
# ---------------------------------------------------------------------------


def _write_pcm16_wav(path: Path, samples: NDArray[np.float32], sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(samples, dtype=np.float32), sample_rate, subtype="PCM_16")
    return path


def write_music_bed_wav(
    path: Path,
    *,
    duration_s: float = 10.0,
    sample_rate: int = 44100,
    channels: int = 2,
    freqs_hz: tuple[float, ...] = (6000.0,),
    amplitude: float = 0.25,
) -> Path:
    """Write a deterministic high-frequency music bed WAV outside speech formants."""
    num_frames = max(1, round(duration_s * sample_rate))
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)
    mono = np.zeros(num_frames, dtype=np.float64)
    scale = amplitude / float(max(1, len(freqs_hz)))
    for freq in freqs_hz:
        mono += scale * np.sin(2.0 * np.pi * freq * t)
    mono_f32 = np.clip(mono, -0.99, 0.99).astype(np.float32)
    if channels == 1:
        data: NDArray[np.float32] = mono_f32
    else:
        data = np.tile(mono_f32[:, np.newaxis], (1, channels))
    return _write_pcm16_wav(path, data, sample_rate)


def write_empty_wav(
    path: Path,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Write a valid 0-frame (0-ms) PCM_16 WAV file."""
    shape: tuple[int, ...] = (0,) if channels == 1 else (0, channels)
    return _write_pcm16_wav(path, np.zeros(shape, dtype=np.float32), sample_rate)


def write_silence_wav(
    path: Path,
    *,
    duration_s: float = 0.5,
    sample_rate: int = 24000,
    channels: int = 1,
) -> Path:
    """Write a pure-zero PCM_16 WAV file."""
    num_frames = max(1, round(duration_s * sample_rate))
    shape: tuple[int, ...] = (num_frames,) if channels == 1 else (num_frames, channels)
    return _write_pcm16_wav(path, np.zeros(shape, dtype=np.float32), sample_rate)


def write_sfx_wav(
    path: Path,
    *,
    duration_s: float = 0.25,
    freq_hz: float = 3500.0,
    sample_rate: int = 44100,
    channels: int = 2,
    amplitude: float = 0.35,
    decay: bool = True,
) -> Path:
    """Write a deterministic 3500 Hz chime SFX WAV distinct from speech and bg music."""
    num_frames = max(1, round(duration_s * sample_rate))
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)
    wave = np.sin(2.0 * np.pi * freq_hz * t)
    if decay:
        env = np.exp(-4.0 * t / max(duration_s, 1e-3))
        fade_n = min(num_frames // 10, round(0.005 * sample_rate))
        if fade_n > 1:
            env[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
            env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
        wave *= env
    mono_f32 = np.clip(amplitude * wave, -0.99, 0.99).astype(np.float32)
    if channels == 1:
        data: NDArray[np.float32] = mono_f32
    else:
        data = np.tile(mono_f32[:, np.newaxis], (1, channels))
    return _write_pcm16_wav(path, data, sample_rate)


def write_ref_voice_wav(
    path: Path,
    *,
    duration_s: float = 4.0,
    f0_hz: float = 155.0,
    sample_rate: int = 24000,
    channels: int = 1,
    rms_dbfs: float = -20.0,
) -> Path:
    """Write a deterministic formant-modulated synthetic speech reference WAV."""
    num_frames = max(1, round(duration_s * sample_rate))
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)
    f0_contour = f0_hz * (1.0 + 0.05 * np.sin(2.0 * np.pi * 1.1 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / float(sample_rate)
    carrier = (
        0.55 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase)
        + 0.16 * np.sin(3.0 * phase)
        + 0.08 * np.sin(5.0 * phase)
    )
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.8 * t)
    sig = carrier * envelope
    rms = float(np.sqrt(np.mean(sig**2)))
    if rms > 0.0:
        sig *= (10.0 ** (rms_dbfs / 20.0)) / rms
    mono_f32 = np.clip(sig, -0.99, 0.99).astype(np.float32)
    if channels == 1:
        data: NDArray[np.float32] = mono_f32
    else:
        data = np.tile(mono_f32[:, np.newaxis], (1, channels))
    return _write_pcm16_wav(path, data, sample_rate)


def write_script(tmp_path: Path, name: str, content: str) -> Path:
    """Write a UTF-8 script file inside tmp_path (creating parent directories)."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def write_yaml(tmp_path: Path, name: str, obj: Any) -> Path:
    """Serialize obj as YAML inside tmp_path (creating parent directories)."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Independent Black-Box Signal & Container Verifiers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioInfo:
    """Decoded audio payload and metadata read independently from disk."""

    samples: NDArray[np.float32]
    sample_rate: int
    channels: int
    num_frames: int
    duration_s: float
    format: str
    subtype: str
    tags: dict[str, str] = field(default_factory=dict)


def _decode_with_ffmpeg(path: Path) -> AudioInfo:
    if _SYSTEM_FFMPEG is None or _SYSTEM_FFPROBE is None:
        raise RuntimeError(f"Cannot decode {path} without system ffmpeg/ffprobe.")
    probe = probe_ffprobe(path)
    cmd = [
        _SYSTEM_FFMPEG,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg decode failed for {path}: {proc.stderr.decode('utf-8', errors='replace')}"
        )
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    channels = max(1, probe.channels)
    num_frames = len(raw) // channels
    samples = np.ascontiguousarray(
        raw[: num_frames * channels].reshape(num_frames, channels),
        dtype=np.float32,
    )
    sr = max(1, probe.sample_rate)
    return AudioInfo(
        samples=samples,
        sample_rate=sr,
        channels=channels,
        num_frames=num_frames,
        duration_s=float(num_frames) / float(sr),
        format=probe.format_name,
        subtype=probe.codec_name,
        tags=dict(probe.tags),
    )


def read_audio_file(path: Path) -> AudioInfo:
    """Read an exported audio file via soundfile with ffmpeg/ffprobe fallback for M4A/etc."""
    try:
        with sf.SoundFile(str(path), "r") as handle:
            samples = np.asarray(handle.read(always_2d=True, dtype="float32"), dtype=np.float32)
            tags: dict[str, str] = {}
            for attr in ("title", "artist", "album", "comment", "date", "copyright", "genre"):
                try:
                    val = getattr(handle, attr, None)
                except sf.LibsndfileError:
                    val = None
                if val is not None and str(val).strip():
                    tags[attr] = str(val).strip()
            num_frames = int(samples.shape[0])
            sr = int(handle.samplerate)
            return AudioInfo(
                samples=samples,
                sample_rate=sr,
                channels=int(handle.channels),
                num_frames=num_frames,
                duration_s=float(num_frames) / float(sr) if sr > 0 else 0.0,
                format=str(handle.format),
                subtype=str(handle.subtype),
                tags=tags,
            )
    except sf.LibsndfileError:
        return _decode_with_ffmpeg(path)


def _k_weighting_sos(sample_rate: int) -> NDArray[np.float64]:
    """De Man (2018) arbitrary-SR bilinear 2-stage K-weighting filter coefficients."""
    sr = float(sample_rate)
    # Stage 1: pre-filter high shelf
    f0_1 = 1681.974450955533
    gain_db = 3.999843853973347
    q_1 = 0.7071752369554196
    k1 = math.tan(math.pi * f0_1 / sr)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh**0.4996667741545416
    a0_1 = 1.0 + k1 / q_1 + k1 * k1
    sos1 = [
        (vh + vb * k1 / q_1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - vh) / a0_1,
        (vh - vb * k1 / q_1 + k1 * k1) / a0_1,
        1.0,
        2.0 * (k1 * k1 - 1.0) / a0_1,
        (1.0 - k1 / q_1 + k1 * k1) / a0_1,
    ]
    # Stage 2: unnormalized RLB high-pass (b=[1, -2, 1])
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    sos2 = [
        1.0,
        -2.0,
        1.0,
        1.0,
        2.0 * (k2 * k2 - 1.0) / a0_2,
        (1.0 - k2 / q_2 + k2 * k2) / a0_2,
    ]
    return np.asarray([sos1, sos2], dtype=np.float64)


def independent_lufs(samples: NDArray[np.float32], sample_rate: int) -> float:
    """Compute ITU-R BS.1770-4 integrated loudness independently in float64."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.shape[0] == 0 or float(np.max(np.abs(arr))) < 1e-7:
        return -math.inf

    filtered = signal.sosfilt(_k_weighting_sos(sample_rate), arr, axis=0)
    block_len = max(1, round(0.4 * sample_rate))
    step_len = max(1, round(0.1 * sample_rate))

    if filtered.shape[0] < block_len:
        power = float(np.sum(np.mean(filtered**2, axis=0)))
        if power <= 0.0:
            return -math.inf
        lufs = -0.691 + 10.0 * math.log10(power)
        return -math.inf if lufs <= -70.0 else lufs

    starts = range(0, filtered.shape[0] - block_len + 1, step_len)
    sq = filtered**2
    cumsum = np.vstack([np.zeros((1, sq.shape[1]), dtype=np.float64), np.cumsum(sq, axis=0)])
    starts_arr = np.asarray(list(starts), dtype=np.int64)
    ends_arr = starts_arr + block_len
    block_means = (cumsum[ends_arr] - cumsum[starts_arr]) / float(block_len)
    block_powers = np.sum(block_means, axis=1)

    with np.errstate(divide="ignore"):
        block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_powers, 1e-30))

    abs_mask = (block_powers > 0.0) & (block_lufs > -70.0)
    if not bool(np.any(abs_mask)):
        return -math.inf

    mean_abs_power = float(np.mean(block_powers[abs_mask]))
    rel_threshold = -0.691 + 10.0 * math.log10(mean_abs_power) - 10.0
    rel_mask = abs_mask & (block_lufs > rel_threshold)
    if not bool(np.any(rel_mask)):
        return -math.inf

    mean_rel_power = float(np.mean(block_powers[rel_mask]))
    if mean_rel_power <= 0.0:
        return -math.inf
    return -0.691 + 10.0 * math.log10(mean_rel_power)


def independent_true_peak_dbtp(samples: NDArray[np.float32]) -> float:
    """Compute 4x oversampled true peak in dBTP using float64 polyphase resampling."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return -math.inf
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    oversampled = signal.resample_poly(arr, 4, 1, axis=0)
    peak = float(np.max(np.abs(oversampled)))
    if peak < 1e-12:
        return -math.inf
    return 20.0 * math.log10(peak)


def _slice_window(
    samples: NDArray[np.float32],
    sample_rate: int,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> NDArray[np.float64]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    i0 = max(0, round(start_s * sample_rate))
    i1 = arr.shape[0] if end_s is None else min(arr.shape[0], round(end_s * sample_rate))
    return arr[i0:i1]


def measure_rms_db(
    samples: NDArray[np.float32],
    sample_rate: int,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> float:
    """Measure broadband RMS level in dBFS over [start_s, end_s]."""
    seg = _slice_window(samples, sample_rate, start_s, end_s)
    if seg.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(seg**2)))
    if rms < 1e-12:
        return -math.inf
    return 20.0 * math.log10(rms)


def measure_band_rms_db(
    samples: NDArray[np.float32],
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> float:
    """Measure 4th-order zero-phase Butterworth bandpass RMS in dBFS."""
    nyq = 0.5 * float(sample_rate)
    hi = min(high_hz, nyq * 0.98)
    lo = max(1.0, low_hz)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=float(sample_rate), output="sos")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    padlen = 3 * (2 * sos.shape[0] + 1)
    if arr.shape[0] <= padlen:
        return -math.inf
    filtered = signal.sosfiltfilt(sos, arr, axis=0)
    seg = _slice_window(filtered.astype(np.float32), sample_rate, start_s, end_s)
    if seg.size == 0:
        return -math.inf
    rms = float(np.sqrt(np.mean(seg**2)))
    if rms < 1e-12:
        return -math.inf
    return 20.0 * math.log10(rms)


def estimate_ducking_delta_db(
    samples: NDArray[np.float32],
    sample_rate: int,
    *,
    speech_window: tuple[float, float],
    pause_window: tuple[float, float],
    music_band_hz: tuple[float, float] = (5500.0, 6500.0),
) -> float:
    """Return pause_band_db - speech_band_db (>0 indicates ducking under speech)."""
    speech_db = measure_band_rms_db(
        samples,
        sample_rate,
        music_band_hz[0],
        music_band_hz[1],
        start_s=speech_window[0],
        end_s=speech_window[1],
    )
    pause_db = measure_band_rms_db(
        samples,
        sample_rate,
        music_band_hz[0],
        music_band_hz[1],
        start_s=pause_window[0],
        end_s=pause_window[1],
    )
    return pause_db - speech_db


def find_active_band_bounds_s(
    samples: NDArray[np.float32],
    sample_rate: int,
    *,
    band_hz: tuple[float, float] = (80.0, 1800.0),
    threshold_db: float = -35.0,
    frame_ms: float = 10.0,
) -> tuple[float, float]:
    """Find (start_s, end_s) of active energy in the specified frequency band."""
    nyq = 0.5 * float(sample_rate)
    hi = min(band_hz[1], nyq * 0.98)
    lo = max(1.0, band_hz[0])
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=float(sample_rate), output="sos")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    mono = np.mean(arr, axis=1)
    padlen = 3 * (2 * sos.shape[0] + 1)
    if mono.shape[0] <= padlen:
        return (0.0, 0.0)
    filtered = signal.sosfiltfilt(sos, mono)
    frame_len = max(1, round((frame_ms / 1000.0) * sample_rate))
    num_frames = len(filtered) // frame_len
    if num_frames == 0:
        return (0.0, float(len(filtered)) / float(sample_rate))
    frames = filtered[: num_frames * frame_len].reshape(num_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    active = np.flatnonzero(db >= threshold_db)
    if len(active) == 0:
        return (0.0, 0.0)
    start_s = float(active[0] * frame_len) / float(sample_rate)
    end_s = float((active[-1] + 1) * frame_len) / float(sample_rate)
    return (start_s, end_s)


def estimate_dominant_f0_hz(
    samples: NDArray[np.float32],
    sample_rate: int,
    *,
    fmin_hz: float = 90.0,
    fmax_hz: float = 320.0,
) -> float:
    """Estimate dominant fundamental frequency f0 via Hann-windowed FFT + parabolic interp."""
    arr = np.asarray(samples, dtype=np.float64)
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    if len(mono) < 64:
        return 0.0

    frame_len = max(256, min(len(mono), round(0.08 * sample_rate)))
    hop = max(64, frame_len // 2)
    starts = list(range(0, max(1, len(mono) - frame_len + 1), hop))
    win = np.hanning(frame_len)
    nfft = max(16384, 1 << (frame_len - 1).bit_length())
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sample_rate))
    band_mask = (freqs >= fmin_hz) & (freqs <= fmax_hz)
    if not bool(np.any(band_mask)):
        return 0.0

    # Weight spectra of active speech frames only.
    frame_energies = [float(np.sqrt(np.mean(mono[s : s + frame_len] ** 2))) for s in starts]
    max_rms = max(frame_energies) if frame_energies else 0.0
    if max_rms < 1e-7:
        return 0.0
    thresh = max(1e-6, 0.30 * max_rms)

    accum_mag = np.zeros(len(freqs), dtype=np.float64)
    active_count = 0
    for s, rms in zip(starts, frame_energies, strict=True):
        if rms < thresh:
            continue
        seg = mono[s : s + frame_len]
        if len(seg) < frame_len:
            seg = np.pad(seg, (0, frame_len - len(seg)))
        spec = np.abs(np.fft.rfft(seg * win, n=nfft))
        accum_mag += spec
        active_count += 1

    if active_count == 0:
        return 0.0

    band_indices = np.flatnonzero(band_mask)
    rel_peak = int(np.argmax(accum_mag[band_indices]))
    peak_idx = int(band_indices[rel_peak])

    if 0 < peak_idx < len(accum_mag) - 1:
        alpha = accum_mag[peak_idx - 1]
        beta = accum_mag[peak_idx]
        gamma = accum_mag[peak_idx + 1]
        denom = alpha - 2.0 * beta + gamma
        delta = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-18 else 0.0
    else:
        delta = 0.0

    bin_hz = float(sample_rate) / float(nfft)
    return float((peak_idx + delta) * bin_hz)


@dataclass(frozen=True)
class FFProbeChapter:
    """Single chapter extracted from container metadata via ffprobe."""

    index: int
    title: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class FFProbeResult:
    """Container format, stream, tag, and chapter metadata parsed from ffprobe."""

    format_name: str
    duration_s: float
    sample_rate: int
    channels: int
    codec_name: str
    tags: dict[str, str]
    chapters: tuple[FFProbeChapter, ...]


def _parse_vorbis_timestamp(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    if ":" not in text:
        try:
            return float(text)
        except ValueError:
            return None
    parts = text.split(":")
    if len(parts) != 3:
        return None
    try:
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


def probe_ffprobe(path: Path) -> FFProbeResult:
    """Inspect container format, stream geometry, tags, and chapters via ffprobe."""
    if _SYSTEM_FFPROBE is None:
        raise RuntimeError("System ffprobe is not available.")
    cmd = [
        _SYSTEM_FFPROBE,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr}")
    payload: dict[str, Any] = json.loads(proc.stdout)

    fmt = payload.get("format", {})
    streams = payload.get("streams", [])
    audio_stream = next(
        (s for s in streams if s.get("codec_type") == "audio"),
        streams[0] if streams else {},
    )

    tags: dict[str, str] = {}
    for source in (audio_stream.get("tags", {}), fmt.get("tags", {})):
        if isinstance(source, Mapping):
            for k, v in source.items():
                tags[str(k).lower()] = str(v)

    duration_s = float(fmt.get("duration") or audio_stream.get("duration") or 0.0)
    sample_rate = int(audio_stream.get("sample_rate") or 0)
    channels = int(audio_stream.get("channels") or 0)
    codec_name = str(audio_stream.get("codec_name") or "")
    format_name = str(fmt.get("format_name") or "")

    chapters: list[FFProbeChapter] = []
    for idx, ch in enumerate(payload.get("chapters", [])):
        tb = Fraction(str(ch.get("time_base") or "1/1000"))
        start_raw = ch.get("start_time")
        end_raw = ch.get("end_time")
        start_s = float(start_raw) if start_raw is not None else float(ch["start"]) * float(tb)
        end_s = float(end_raw) if end_raw is not None else float(ch["end"]) * float(tb)
        ch_tags = {str(k).lower(): str(v) for k, v in (ch.get("tags") or {}).items()}
        title = ch_tags.get("title", f"Chapter {idx + 1}")
        chapters.append(FFProbeChapter(index=idx, title=title, start_s=start_s, end_s=end_s))

    if not chapters:
        # Vorbis comment fallback (CHAPTER001 / CHAPTER001NAME) for FLAC/OGG.
        vorbis_entries: list[tuple[int, float, str]] = []
        for key, val in tags.items():
            if key.startswith("chapter") and len(key) == 10 and key[7:].isdigit():
                num = int(key[7:])
                ts = _parse_vorbis_timestamp(val)
                if ts is not None:
                    title = tags.get(f"chapter{num:03d}name", f"Chapter {num}")
                    vorbis_entries.append((num, ts, title))
        vorbis_entries.sort(key=lambda item: item[0])
        for idx, (_num, start_s, title) in enumerate(vorbis_entries):
            end_s = (
                vorbis_entries[idx + 1][1]
                if idx + 1 < len(vorbis_entries)
                else max(start_s, duration_s)
            )
            chapters.append(FFProbeChapter(index=idx, title=title, start_s=start_s, end_s=end_s))

    return FFProbeResult(
        format_name=format_name,
        duration_s=duration_s,
        sample_rate=sample_rate,
        channels=channels,
        codec_name=codec_name,
        tags=tags,
        chapters=tuple(chapters),
    )
