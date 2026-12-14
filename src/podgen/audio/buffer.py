"""Immutable float32 AudioBuffer and mix-geometry resolution."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeGuard

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

from podgen.exceptions import AudioProcessingError
from podgen.models import ChannelsOption, SampleRateOption, SynthesizedAudio

_VALID_FADE_CURVES: frozenset[str] = frozenset({"linear", "cosine"})


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if not _is_strict_int(value):
        raise AudioProcessingError(f"{name} must be an integer (not bool), got {value!r}.")
    if min_value is not None and value < min_value:
        raise AudioProcessingError(f"{name} must be >= {min_value}, got {value!r}.")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
) -> float:
    if not _is_real_number(value):
        raise AudioProcessingError(f"{name} must be a real number (not bool), got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise AudioProcessingError(f"{name} must be finite, got {value!r}.")
    if min_value is not None and numeric < min_value:
        raise AudioProcessingError(f"{name} must be >= {min_value}, got {value!r}.")
    return numeric


@dataclass(frozen=True, slots=True, eq=False)
class AudioBuffer:
    """Immutable 2-D ``(N, C)`` ``float32`` PCM audio buffer (1 or 2 channels)."""

    samples: NDArray[np.float32]
    sample_rate: int

    def __post_init__(self) -> None:
        sr = _require_int(self.sample_rate, "sample_rate", min_value=1)
        object.__setattr__(self, "sample_rate", sr)

        if not isinstance(self.samples, np.ndarray):
            raise AudioProcessingError(
                f"AudioBuffer 'samples' must be a numpy.ndarray, got {type(self.samples).__name__}."
            )
        if self.samples.dtype == np.bool_ or not (
            np.issubdtype(self.samples.dtype, np.integer)
            or np.issubdtype(self.samples.dtype, np.floating)
        ):
            raise AudioProcessingError(
                f"AudioBuffer 'samples' must have a real numeric dtype, got {self.samples.dtype}."
            )

        raw = self.samples
        if raw.ndim == 1:
            raw = raw[:, np.newaxis]
        elif raw.ndim != 2:
            raise AudioProcessingError(
                f"AudioBuffer 'samples' must be 1-D or 2-D, got shape {raw.shape}."
            )

        if raw.shape[1] not in (1, 2):
            raise AudioProcessingError(f"AudioBuffer supports 1 or 2 channels, got {raw.shape[1]}.")

        arr: NDArray[np.float32] = np.array(raw, dtype=np.float32, order="C", copy=True)
        if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
            raise AudioProcessingError(
                "AudioBuffer 'samples' contains non-finite values (NaN or Inf)."
            )
        arr.flags.writeable = False
        object.__setattr__(self, "samples", arr)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AudioBuffer):
            return NotImplemented
        return (
            self.sample_rate == other.sample_rate
            and self.samples.shape == other.samples.shape
            and bool(np.array_equal(self.samples, other.samples))
        )

    __hash__ = None  # type: ignore[assignment]

    @property
    def num_frames(self) -> int:
        """Number of sample frames ``N``."""
        return int(self.samples.shape[0])

    @property
    def num_channels(self) -> int:
        """Channel count ``C`` (1 for mono, 2 for stereo)."""
        return int(self.samples.shape[1])

    @property
    def duration_s(self) -> float:
        """Duration of the buffer in seconds."""
        return float(self.num_frames) / float(self.sample_rate)

    @property
    def peak_linear(self) -> float:
        """Maximum absolute sample magnitude (0.0 for empty buffers)."""
        if self.num_frames == 0:
            return 0.0
        return float(np.max(np.abs(self.samples)))

    @property
    def peak_dbfs(self) -> float:
        """Peak amplitude in dBFS (``-inf`` when below ``1e-12``)."""
        peak = self.peak_linear
        if peak < 1e-12:
            return -math.inf
        return 20.0 * math.log10(peak)

    @property
    def rms_linear(self) -> float:
        """Root-mean-square amplitude across all samples (0.0 for empty buffers)."""
        if self.num_frames == 0:
            return 0.0
        sq_mean = float(np.mean(self.samples.astype(np.float64) ** 2))
        return math.sqrt(sq_mean)

    @property
    def rms_dbfs(self) -> float:
        """RMS amplitude in dBFS (``-inf`` when below ``1e-12``)."""
        rms = self.rms_linear
        if rms < 1e-12:
            return -math.inf
        return 20.0 * math.log10(rms)

    @property
    def is_silent(self) -> bool:
        """True if the buffer is empty or has peak amplitude below ``1e-7``."""
        return self.num_frames == 0 or self.peak_linear < 1e-7

    @classmethod
    def silence(cls, duration_s: float, sample_rate: int, channels: int = 1) -> AudioBuffer:
        """Create a silent ``AudioBuffer`` of ``duration_s`` seconds."""
        dur = _require_finite_float(duration_s, "duration_s", min_value=0.0)
        sr = _require_int(sample_rate, "sample_rate", min_value=1)
        ch = _require_int(channels, "channels")
        if ch not in (1, 2):
            raise AudioProcessingError(f"channels must be 1 or 2, got {ch!r}.")
        num_frames = round(dur * sr)
        return cls(samples=np.zeros((num_frames, ch), dtype=np.float32), sample_rate=sr)

    @classmethod
    def from_synthesized(cls, synth: SynthesizedAudio) -> AudioBuffer:
        """Convert a provider ``SynthesizedAudio`` payload into an ``AudioBuffer``."""
        if not isinstance(synth, SynthesizedAudio):
            raise AudioProcessingError(
                f"Expected SynthesizedAudio instance, got {type(synth).__name__}."
            )
        return cls(samples=synth.samples, sample_rate=synth.sample_rate)

    @classmethod
    def concat(cls, buffers: Sequence[AudioBuffer]) -> AudioBuffer:
        """Concatenate one or more matching ``AudioBuffer`` instances in O(N) time."""
        if not buffers:
            raise AudioProcessingError("AudioBuffer.concat requires at least one buffer.")
        first = buffers[0]
        if not isinstance(first, AudioBuffer):
            raise AudioProcessingError(
                f"AudioBuffer.concat expects AudioBuffer items, got {type(first).__name__}."
            )
        sr = first.sample_rate
        ch = first.num_channels
        arrays: list[NDArray[np.float32]] = []
        for idx, buf in enumerate(buffers):
            if not isinstance(buf, AudioBuffer):
                raise AudioProcessingError(
                    f"AudioBuffer.concat item {idx} is {type(buf).__name__}, expected AudioBuffer."
                )
            if buf.sample_rate != sr or buf.num_channels != ch:
                raise AudioProcessingError(
                    f"AudioBuffer.concat mismatch at index {idx}: "
                    f"expected ({sr} Hz, {ch} ch), got ({buf.sample_rate} Hz, {buf.num_channels} ch)."
                )
            arrays.append(buf.samples)
        combined = np.concatenate(arrays, axis=0)
        return cls(samples=combined, sample_rate=sr)

    def resample(self, target_sr: int) -> AudioBuffer:
        """Resample rationally to ``target_sr`` Hz using ``scipy.signal.resample_poly``."""
        sr = _require_int(target_sr, "target_sr", min_value=1)
        if sr == self.sample_rate:
            return self
        if self.num_frames == 0:
            return AudioBuffer(
                samples=np.zeros((0, self.num_channels), dtype=np.float32),
                sample_rate=sr,
            )
        g = math.gcd(sr, self.sample_rate)
        up = sr // g
        down = self.sample_rate // g
        resampled_raw = resample_poly(self.samples.astype(np.float64), up, down, axis=0)
        resampled = np.asarray(resampled_raw, dtype=np.float32)
        return AudioBuffer(samples=resampled, sample_rate=sr)

    def to_mono(self) -> AudioBuffer:
        """Downmix stereo ``(N, 2)`` to mono ``(N, 1)`` via channel mean."""
        if self.num_channels == 1:
            return self
        mono = np.mean(self.samples.astype(np.float64), axis=1, keepdims=True).astype(np.float32)
        return AudioBuffer(samples=mono, sample_rate=self.sample_rate)

    def to_stereo(self) -> AudioBuffer:
        """Upmix mono ``(N, 1)`` to dual-mono stereo ``(N, 2)``."""
        if self.num_channels == 2:
            return self
        stereo = np.repeat(self.samples, 2, axis=1)
        return AudioBuffer(samples=stereo, sample_rate=self.sample_rate)

    def match_channels(self, target_channels: int) -> AudioBuffer:
        """Convert to ``target_channels`` (1 or 2)."""
        ch = _require_int(target_channels, "target_channels")
        if ch == 1:
            return self.to_mono()
        if ch == 2:
            return self.to_stereo()
        raise AudioProcessingError(f"target_channels must be 1 or 2, got {ch!r}.")

    def apply_gain_db(self, db: float) -> AudioBuffer:
        """Apply a linear gain corresponding to ``db`` decibels."""
        gain_db = _require_finite_float(db, "db")
        if gain_db == 0.0 or self.num_frames == 0:
            return self
        scale = 10.0 ** (gain_db / 20.0)
        scaled = (self.samples.astype(np.float64) * scale).astype(np.float32)
        return AudioBuffer(samples=scaled, sample_rate=self.sample_rate)

    def fade_in(
        self,
        duration_s: float,
        *,
        curve: Literal["linear", "cosine"] = "cosine",
    ) -> AudioBuffer:
        """Apply a non-destructive fade-in over ``duration_s`` (clamped to clip length)."""
        dur = _require_finite_float(duration_s, "duration_s", min_value=0.0)
        if curve not in _VALID_FADE_CURVES:
            raise AudioProcessingError(f"Fade curve must be 'linear' or 'cosine', got {curve!r}.")
        if dur == 0.0 or self.num_frames == 0:
            return self
        fade_frames = min(self.num_frames, round(dur * self.sample_rate))
        if fade_frames == 0:
            return self
        t = np.linspace(0.0, 1.0, fade_frames, endpoint=True, dtype=np.float64)
        ramp = t if curve == "linear" else 0.5 * (1.0 - np.cos(np.pi * t))
        out = self.samples.astype(np.float64, copy=True)
        out[:fade_frames, :] *= ramp[:, np.newaxis]
        return AudioBuffer(samples=out.astype(np.float32), sample_rate=self.sample_rate)

    def fade_out(
        self,
        duration_s: float,
        *,
        curve: Literal["linear", "cosine"] = "cosine",
    ) -> AudioBuffer:
        """Apply a non-destructive fade-out over ``duration_s`` (clamped to clip length)."""
        dur = _require_finite_float(duration_s, "duration_s", min_value=0.0)
        if curve not in _VALID_FADE_CURVES:
            raise AudioProcessingError(f"Fade curve must be 'linear' or 'cosine', got {curve!r}.")
        if dur == 0.0 or self.num_frames == 0:
            return self
        fade_frames = min(self.num_frames, round(dur * self.sample_rate))
        if fade_frames == 0:
            return self
        t = np.linspace(0.0, 1.0, fade_frames, endpoint=True, dtype=np.float64)
        ramp = (1.0 - t) if curve == "linear" else 0.5 * (1.0 + np.cos(np.pi * t))
        out = self.samples.astype(np.float64, copy=True)
        out[-fade_frames:, :] *= ramp[:, np.newaxis]
        return AudioBuffer(samples=out.astype(np.float32), sample_rate=self.sample_rate)

    def slice_frames(self, start: int, end: int | None = None) -> AudioBuffer:
        """Slice frame range ``[start, end)`` with upper bound clamped to ``num_frames``."""
        s = _require_int(start, "start", min_value=0)
        e: int | None = None
        if end is not None:
            e = _require_int(end, "end", min_value=0)
            if e < s:
                raise AudioProcessingError(f"slice end ({e}) must be >= start ({s}).")
        clamped_s = min(s, self.num_frames)
        clamped_e = self.num_frames if e is None else min(e, self.num_frames)
        return AudioBuffer(
            samples=self.samples[clamped_s:clamped_e, :],
            sample_rate=self.sample_rate,
        )

    def slice_samples(self, start: int, end: int | None = None) -> AudioBuffer:
        """Exact alias for :meth:`slice_frames`."""
        return self.slice_frames(start, end)

    def slice_seconds(self, start_s: float, end_s: float | None = None) -> AudioBuffer:
        """Slice time range ``[start_s, end_s)`` in seconds (clamped to ``duration_s``)."""
        s_sec = _require_finite_float(start_s, "start_s", min_value=0.0)
        e_frame: int | None = None
        if end_s is not None:
            e_sec = _require_finite_float(end_s, "end_s", min_value=0.0)
            if e_sec < s_sec:
                raise AudioProcessingError(f"slice end_s ({e_sec}) must be >= start_s ({s_sec}).")
            e_frame = round(e_sec * self.sample_rate)
        s_frame = round(s_sec * self.sample_rate)
        return self.slice_frames(s_frame, e_frame)


def resolve_mix_geometry(
    *,
    sample_rate: SampleRateOption | int = "auto",
    channels: ChannelsOption | int = "auto",
    speech_buffers: Sequence[AudioBuffer] = (),
    assets: Sequence[AudioBuffer | None] = (),
    default_speech_sr: int = 24000,
) -> tuple[int, int]:
    """Resolve output ``(sample_rate, channels)`` while ignoring empty/silent assets."""
    default_sr = _require_int(default_speech_sr, "default_speech_sr", min_value=1)
    active_speech = [buf for buf in speech_buffers if not buf.is_silent]
    active_assets = [asset for asset in assets if asset is not None and not asset.is_silent]

    if isinstance(sample_rate, bool):
        raise AudioProcessingError(f"sample_rate cannot be a bool, got {sample_rate!r}.")
    if isinstance(sample_rate, int):
        if sample_rate not in (24000, 44100, 48000):
            raise AudioProcessingError(
                f"Unsupported sample_rate {sample_rate!r}; expected 24000, 44100, 48000, or 'auto'."
            )
        resolved_sr = sample_rate
    elif isinstance(sample_rate, str):
        sr_norm = sample_rate.strip().lower()
        if sr_norm == "auto":
            if active_assets:
                max_asset_sr = max(asset.sample_rate for asset in active_assets)
                resolved_sr = 48000 if max_asset_sr >= 48000 else 44100
            else:
                resolved_sr = default_sr
        elif sr_norm in ("24000", "44100", "48000"):
            resolved_sr = int(sr_norm)
        else:
            raise AudioProcessingError(
                f"Unsupported sample_rate {sample_rate!r}; expected 'auto', '24000', '44100', or '48000'."
            )
    else:
        raise AudioProcessingError(f"Unsupported sample_rate type {type(sample_rate).__name__}.")

    if isinstance(channels, bool):
        raise AudioProcessingError(f"channels cannot be a bool, got {channels!r}.")
    if isinstance(channels, int):
        if channels not in (1, 2):
            raise AudioProcessingError(
                f"Unsupported channels {channels!r}; expected 1, 2, or 'auto'."
            )
        resolved_ch = channels
    elif isinstance(channels, str):
        ch_norm = channels.strip().lower()
        if ch_norm == "auto":
            all_active = [*active_speech, *active_assets]
            resolved_ch = 2 if any(buf.num_channels == 2 for buf in all_active) else 1
        elif ch_norm == "mono":
            resolved_ch = 1
        elif ch_norm == "stereo":
            resolved_ch = 2
        else:
            raise AudioProcessingError(
                f"Unsupported channels {channels!r}; expected 'auto', 'mono', or 'stereo'."
            )
    else:
        raise AudioProcessingError(f"Unsupported channels type {type(channels).__name__}.")

    return (resolved_sr, resolved_ch)


__all__ = ["AudioBuffer", "resolve_mix_geometry"]
