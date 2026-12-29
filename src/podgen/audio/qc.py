"""EBU R128 broadcast QC profiles, turn-level neural TTS anomaly guard, and QC reporting."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch

from podgen.audio.buffer import AudioBuffer, _require_finite_float
from podgen.audio.loudness import LoudnessMetrics, measure_ebu_r128_metrics
from podgen.audio.mastering import LimiterStats
from podgen.exceptions import AudioProcessingError
from podgen.tts.text_guard import count_cjk_chars, count_words, is_cjk_text

AnomalyCode = Literal[
    "SILENT_TURN",
    "HARD_CLIPPING",
    "LOW_FREQ_DRONE",
    "DURATION_TOO_LONG",
    "DURATION_TOO_SHORT",
]

_SILENT_TURN_PEAK_THRESHOLD: float = 1e-5
_HARD_CLIP_THRESHOLD: float = 0.999
_HARD_CLIP_MIN_CONSECUTIVE: int = 8
_DRONE_CUTOFF_HZ: float = 65.0
_SPEECH_BAND_HIGH_HZ: float = 4000.0
_DRONE_ENERGY_RATIO_THRESHOLD: float = 0.65
_MIN_DRONE_FRAMES: int = 64
_MIN_WORDS_FOR_DURATION_CHECK: int = 3
_MIN_CJK_CHARS_FOR_DURATION_CHECK: int = 6


def _json_safe_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True)
class QCProfile:
    """Broadcast / podcast platform audio quality-control thresholds."""

    name: str
    target_lufs: float
    lufs_tolerance_lu: float
    max_true_peak_dbtp: float
    max_lra_lu: float
    max_dc_offset: float
    max_speaker_drift_lu: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise AudioProcessingError("QCProfile 'name' must be a non-empty string.")
        _require_finite_float(self.target_lufs, "target_lufs")
        _require_finite_float(self.lufs_tolerance_lu, "lufs_tolerance_lu", min_value=0.0)
        _require_finite_float(self.max_true_peak_dbtp, "max_true_peak_dbtp")
        _require_finite_float(self.max_lra_lu, "max_lra_lu", min_value=0.0)
        _require_finite_float(self.max_dc_offset, "max_dc_offset", min_value=0.0)
        _require_finite_float(self.max_speaker_drift_lu, "max_speaker_drift_lu", min_value=0.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile thresholds to a JSON-safe dictionary."""
        return {
            "name": self.name,
            "target_lufs": float(self.target_lufs),
            "lufs_tolerance_lu": float(self.lufs_tolerance_lu),
            "max_true_peak_dbtp": float(self.max_true_peak_dbtp),
            "max_lra_lu": float(self.max_lra_lu),
            "max_dc_offset": float(self.max_dc_offset),
            "max_speaker_drift_lu": float(self.max_speaker_drift_lu),
        }


QC_PROFILES: dict[str, QCProfile] = {
    "apple_podcasts": QCProfile(
        name="apple_podcasts",
        target_lufs=-16.0,
        lufs_tolerance_lu=1.0,
        max_true_peak_dbtp=-1.0,
        max_lra_lu=18.0,
        max_dc_offset=0.01,
        max_speaker_drift_lu=3.0,
    ),
    "spotify": QCProfile(
        name="spotify",
        target_lufs=-14.0,
        lufs_tolerance_lu=1.0,
        max_true_peak_dbtp=-1.0,
        max_lra_lu=18.0,
        max_dc_offset=0.01,
        max_speaker_drift_lu=3.0,
    ),
    "ebu_r128": QCProfile(
        name="ebu_r128",
        target_lufs=-23.0,
        lufs_tolerance_lu=0.5,
        max_true_peak_dbtp=-1.0,
        max_lra_lu=15.0,
        max_dc_offset=0.01,
        max_speaker_drift_lu=3.0,
    ),
    "mono_speech": QCProfile(
        name="mono_speech",
        target_lufs=-19.0,
        lufs_tolerance_lu=1.0,
        max_true_peak_dbtp=-1.0,
        max_lra_lu=18.0,
        max_dc_offset=0.01,
        max_speaker_drift_lu=3.0,
    ),
}


@dataclass(frozen=True)
class TurnAnomaly:
    """Single pre-cache neural TTS anomaly detected on a synthesized turn."""

    code: AnomalyCode
    message: str
    metric: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize anomaly to a JSON-safe dictionary."""
        return {
            "code": self.code,
            "message": self.message,
            "metric": _json_safe_float(self.metric),
        }


@dataclass(frozen=True)
class QCCheckResult:
    """Outcome of a single broadcast QC check."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize check outcome to a JSON-safe dictionary."""
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AudioQCReport:
    """Broadcast quality-control evaluation report for a mastered audio asset."""

    profile: str
    passed: bool
    metrics: LoudnessMetrics
    limiter: LimiterStats | None
    speaker_lufs: dict[str, float]
    checks: tuple[QCCheckResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full QC report to a JSON-safe dictionary."""
        return {
            "profile": self.profile,
            "passed": self.passed,
            "metrics": self.metrics.to_dict(),
            "limiter": self.limiter.to_dict() if self.limiter is not None else None,
            "speaker_lufs": {
                speaker: _json_safe_float(val) for speaker, val in self.speaker_lufs.items()
            },
            "checks": [check.to_dict() for check in self.checks],
        }


def _max_consecutive_true(mask: NDArray[np.bool_]) -> int:
    """Return the longest contiguous run of True values in a 1-D boolean array."""
    if not bool(np.any(mask)):
        return 0
    padded = np.empty(mask.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return int(np.max(edges[1::2] - edges[0::2]))


def _low_freq_drone_ratio(buf: AudioBuffer) -> float:
    """Compute Welch PSD energy fraction in ``(0, 65) Hz`` relative to ``(0, 4000] Hz``."""
    n = buf.num_frames
    if n < _MIN_DRONE_FRAMES:
        return 0.0

    mono = np.mean(buf.samples.astype(np.float64), axis=1)
    mono = mono - float(np.mean(mono))
    if float(np.dot(mono, mono)) <= 1e-18:
        return 0.0

    nperseg = min(n, max(256, round(0.5 * buf.sample_rate)))
    freqs_raw, psd_raw = welch(
        mono,
        fs=float(buf.sample_rate),
        window="hann",
        nperseg=nperseg,
        detrend=False,
    )
    freqs = np.asarray(freqs_raw, dtype=np.float64)
    psd = np.asarray(psd_raw, dtype=np.float64)

    low_mask = (freqs > 0.0) & (freqs < _DRONE_CUTOFF_HZ)
    speech_mask = (freqs >= _DRONE_CUTOFF_HZ) & (freqs <= _SPEECH_BAND_HIGH_HZ)

    e_low = float(np.sum(psd[low_mask])) if bool(np.any(low_mask)) else 0.0
    e_speech = float(np.sum(psd[speech_mask])) if bool(np.any(speech_mask)) else 0.0
    total = e_low + e_speech
    if total <= 1e-18:
        return 0.0
    return e_low / total


def inspect_turn_audio(
    buf: AudioBuffer,
    text: str,
    *,
    speed: float = 1.0,
    is_whisper: bool = False,
) -> tuple[TurnAnomaly, ...]:
    """Inspect a synthesized turn buffer for neural TTS anomalies prior to caching.

    Checks:
    1. ``SILENT_TURN``: empty buffer or peak linear amplitude ``< 1e-5``.
    2. ``HARD_CLIPPING``: ``>= 8`` consecutive samples at ``|x| >= 0.999`` on any channel.
    3. ``LOW_FREQ_DRONE``: sub-65 Hz Welch PSD energy fraction ``> 0.65`` vs 65..4000 Hz
       (skipped when silent or ``is_whisper=True``; safe for deep ~85 Hz voices and
       ``FakeTTSProvider`` 110-780 Hz).
    4. ``DURATION_TOO_LONG`` / ``DURATION_TOO_SHORT``: speech-rate bounds for turns with
       ``>= 3`` words or ``>= 6`` CJK characters.
    """
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"inspect_turn_audio expects an AudioBuffer, got {type(buf).__name__}."
        )
    if not isinstance(text, str):
        raise AudioProcessingError(f"text must be a str, got {type(text).__name__}.")
    spd = _require_finite_float(speed, "speed")
    if spd <= 0.0:
        raise AudioProcessingError(f"speed must be > 0, got {spd!r}.")
    if not isinstance(is_whisper, bool):
        raise AudioProcessingError(f"is_whisper must be a bool, got {is_whisper!r}.")

    anomalies: list[TurnAnomaly] = []

    peak = buf.peak_linear
    is_silent_turn = buf.num_frames == 0 or peak < _SILENT_TURN_PEAK_THRESHOLD
    if is_silent_turn:
        anomalies.append(
            TurnAnomaly(
                code="SILENT_TURN",
                message=(
                    f"Turn audio is empty or near-silent "
                    f"(frames={buf.num_frames}, peak={peak:.2e} < {_SILENT_TURN_PEAK_THRESHOLD:.0e})."
                ),
                metric=peak,
            )
        )
        if buf.num_frames == 0:
            return tuple(anomalies)

    # Consecutive full-scale clipping detection per channel.
    max_clip_run = 0
    for ch in range(buf.num_channels):
        clip_mask = np.abs(buf.samples[:, ch]) >= _HARD_CLIP_THRESHOLD
        run = _max_consecutive_true(clip_mask)
        if run > max_clip_run:
            max_clip_run = run
    if max_clip_run >= _HARD_CLIP_MIN_CONSECUTIVE:
        anomalies.append(
            TurnAnomaly(
                code="HARD_CLIPPING",
                message=(
                    f"Detected {max_clip_run} consecutive clipped samples "
                    f"(|x| >= {_HARD_CLIP_THRESHOLD}, limit < {_HARD_CLIP_MIN_CONSECUTIVE})."
                ),
                metric=float(max_clip_run),
            )
        )

    # Sub-65 Hz drone detection (skipped when silent or whisper).
    if not is_silent_turn and not is_whisper:
        drone_ratio = _low_freq_drone_ratio(buf)
        if drone_ratio > _DRONE_ENERGY_RATIO_THRESHOLD:
            anomalies.append(
                TurnAnomaly(
                    code="LOW_FREQ_DRONE",
                    message=(
                        f"Sub-{_DRONE_CUTOFF_HZ:.0f} Hz energy ratio is {drone_ratio:.3f} "
                        f"(> {_DRONE_ENERGY_RATIO_THRESHOLD:.2f})."
                    ),
                    metric=drone_ratio,
                )
            )

    # Speech-rate duration bounds check.
    effective_words: float | None = None
    if is_cjk_text(text):
        cjk_count = count_cjk_chars(text)
        if cjk_count >= _MIN_CJK_CHARS_FOR_DURATION_CHECK:
            effective_words = cjk_count / 2.0
    else:
        word_count = count_words(text)
        if word_count >= _MIN_WORDS_FOR_DURATION_CHECK:
            effective_words = float(word_count)

    if effective_words is not None:
        dur = buf.duration_s
        max_dur = max(6.0, (effective_words * 1.4) / spd + 3.0)
        min_dur = max(0.15, (effective_words * 0.06) / spd)
        if dur > max_dur:
            anomalies.append(
                TurnAnomaly(
                    code="DURATION_TOO_LONG",
                    message=(
                        f"Turn duration {dur:.2f}s exceeds upper bound {max_dur:.2f}s "
                        f"(words={effective_words:.1f}, speed={spd:.2f})."
                    ),
                    metric=dur,
                )
            )
        elif dur < min_dur:
            anomalies.append(
                TurnAnomaly(
                    code="DURATION_TOO_SHORT",
                    message=(
                        f"Turn duration {dur:.2f}s is below lower bound {min_dur:.2f}s "
                        f"(words={effective_words:.1f}, speed={spd:.2f})."
                    ),
                    metric=dur,
                )
            )

    return tuple(anomalies)


def _resolve_qc_profile(profile: str | QCProfile) -> QCProfile:
    if isinstance(profile, QCProfile):
        return profile
    if isinstance(profile, str):
        key = profile.strip().lower()
        if key in QC_PROFILES:
            return QC_PROFILES[key]
        available = ", ".join(sorted(QC_PROFILES))
        raise AudioProcessingError(f"Unknown QC profile {profile!r}. Available: {available}.")
    raise AudioProcessingError(
        f"profile must be a profile name (str) or QCProfile, got {type(profile).__name__}."
    )


def evaluate_qc(
    buf_or_metrics: AudioBuffer | LoudnessMetrics,
    *,
    profile: str | QCProfile = "apple_podcasts",
    limiter: LimiterStats | None = None,
    speaker_lufs: Mapping[str, float] | None = None,
) -> AudioQCReport:
    """Evaluate mastered audio or precomputed metrics against a broadcast ``QCProfile``."""
    resolved_profile = _resolve_qc_profile(profile)
    if limiter is not None and not isinstance(limiter, LimiterStats):
        raise AudioProcessingError(
            f"limiter must be a LimiterStats or None, got {type(limiter).__name__}."
        )

    if isinstance(buf_or_metrics, AudioBuffer):
        metrics = measure_ebu_r128_metrics(
            buf_or_metrics,
            true_peak_dbtp=limiter.true_peak_dbtp if limiter is not None else None,
        )
    elif isinstance(buf_or_metrics, LoudnessMetrics):
        metrics = buf_or_metrics
    else:
        raise AudioProcessingError(
            "evaluate_qc expects an AudioBuffer or LoudnessMetrics, "
            f"got {type(buf_or_metrics).__name__}."
        )

    speaker_map: dict[str, float] = {}
    if speaker_lufs is not None:
        for spk, val in speaker_lufs.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise AudioProcessingError(
                    f"speaker_lufs[{spk!r}] must be a real number, got {val!r}."
                )
            speaker_map[str(spk)] = float(val)

    checks: list[QCCheckResult] = []

    # 1. Integrated loudness target ± tolerance
    lufs = metrics.integrated_lufs
    lufs_ok = (
        math.isfinite(lufs)
        and abs(lufs - resolved_profile.target_lufs) <= resolved_profile.lufs_tolerance_lu
    )
    lufs_str = f"{lufs:.2f}" if math.isfinite(lufs) else str(lufs)
    checks.append(
        QCCheckResult(
            name="integrated_lufs",
            passed=lufs_ok,
            detail=(
                f"{lufs_str} LUFS (target {resolved_profile.target_lufs:.1f} "
                f"+/- {resolved_profile.lufs_tolerance_lu:.1f} LUFS)"
            ),
        )
    )

    # 2. True-peak ceiling
    tp = metrics.true_peak_dbtp
    tp_ok = not math.isnan(tp) and tp <= resolved_profile.max_true_peak_dbtp
    tp_str = f"{tp:.2f}" if math.isfinite(tp) else str(tp)
    checks.append(
        QCCheckResult(
            name="true_peak_dbtp",
            passed=tp_ok,
            detail=f"{tp_str} dBTP (max {resolved_profile.max_true_peak_dbtp:.1f} dBTP)",
        )
    )

    # 3. Loudness range (LRA)
    lra = metrics.loudness_range_lu
    lra_ok = math.isfinite(lra) and lra <= resolved_profile.max_lra_lu
    lra_str = f"{lra:.2f}" if math.isfinite(lra) else str(lra)
    checks.append(
        QCCheckResult(
            name="loudness_range_lu",
            passed=lra_ok,
            detail=f"{lra_str} LU (max {resolved_profile.max_lra_lu:.1f} LU)",
        )
    )

    # 4. DC offset
    dc = metrics.dc_offset
    dc_ok = math.isfinite(dc) and dc <= resolved_profile.max_dc_offset
    dc_str = f"{dc:.6f}" if math.isfinite(dc) else str(dc)
    checks.append(
        QCCheckResult(
            name="dc_offset",
            passed=dc_ok,
            detail=f"{dc_str} (max {resolved_profile.max_dc_offset:.4f})",
        )
    )

    # 5. Multi-speaker loudness balance (when >= 2 finite speaker measurements exist)
    finite_speakers = [v for v in speaker_map.values() if math.isfinite(v)]
    if len(finite_speakers) >= 2:
        drift = max(finite_speakers) - min(finite_speakers)
        drift_ok = drift <= resolved_profile.max_speaker_drift_lu
        checks.append(
            QCCheckResult(
                name="speaker_balance",
                passed=drift_ok,
                detail=(
                    f"{drift:.2f} LU drift across {len(finite_speakers)} speakers "
                    f"(max {resolved_profile.max_speaker_drift_lu:.1f} LU)"
                ),
            )
        )

    checks_tuple = tuple(checks)
    return AudioQCReport(
        profile=resolved_profile.name,
        passed=all(c.passed for c in checks_tuple),
        metrics=metrics,
        limiter=limiter,
        speaker_lufs=speaker_map,
        checks=checks_tuple,
    )


__all__ = [
    "QC_PROFILES",
    "AnomalyCode",
    "AudioQCReport",
    "QCCheckResult",
    "QCProfile",
    "TurnAnomaly",
    "evaluate_qc",
    "inspect_turn_audio",
]
