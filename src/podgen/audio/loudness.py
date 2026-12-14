"""In-house ITU-R BS.1770-4 / EBU R128 loudness meter and 4x true-peak measurement."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly, sosfilt

from podgen.audio.buffer import AudioBuffer, _require_finite_float, _require_int
from podgen.exceptions import AudioProcessingError

MONO_TO_STEREO_LUFS_DELTA: float = 10.0 * math.log10(2.0)

_MIN_K_WEIGHTING_SR: int = 3365
_ABSOLUTE_GATE_LKFS: float = -70.0


def k_weighting_sos(sample_rate: int) -> NDArray[np.float64]:
    """Return 2-stage BS.1770-4 K-weighting SOS filter using De Man (2018) bilinear transform.

    Stage 2 RLB numerator intentionally remains unnormalized ``[1.0, -2.0, 1.0]`` per
    ITU-R BS.1770-4 Table 2 so a 0 dBFS 1 kHz sine measures ~-3.0036 LUFS (mono) /
    ~+0.0067 LUFS (stereo) at 48 kHz.
    """
    sr = _require_int(sample_rate, "sample_rate", min_value=1)
    if sr < _MIN_K_WEIGHTING_SR:
        raise AudioProcessingError(
            f"K-weighting requires sample_rate > 3364 Hz (half-Nyquist > 1682 Hz), got {sr}."
        )

    # Stage 1: Head-effect high-shelf pre-filter.
    f0_1 = 1681.974450955533
    g_db = 3.999843853973347
    q_1 = 0.7071752369554196
    k1 = math.tan(math.pi * f0_1 / float(sr))
    vh = 10.0 ** (g_db / 20.0)
    vb = vh**0.4996667741545416
    a0_1 = 1.0 + k1 / q_1 + k1 * k1
    b0_1 = (vh + vb * k1 / q_1 + k1 * k1) / a0_1
    b1_1 = 2.0 * (k1 * k1 - vh) / a0_1
    b2_1 = (vh - vb * k1 / q_1 + k1 * k1) / a0_1
    a1_1 = 2.0 * (k1 * k1 - 1.0) / a0_1
    a2_1 = (1.0 - k1 / q_1 + k1 * k1) / a0_1

    # Stage 2: Revised Low-frequency B-weighting (RLB) high-pass filter.
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / float(sr))
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    a1_2 = 2.0 * (k2 * k2 - 1.0) / a0_2
    a2_2 = (1.0 - k2 / q_2 + k2 * k2) / a0_2

    return np.array(
        [
            [b0_1, b1_1, b2_1, 1.0, a1_1, a2_1],
            [1.0, -2.0, 1.0, 1.0, a1_2, a2_2],
        ],
        dtype=np.float64,
    )


def measure_integrated_lufs(buf: AudioBuffer) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness in LUFS.

    Includes an ungated single-block fallback for clips shorter than 400 ms and
    returns ``-math.inf`` for silent or ``<= -70.0 LKFS`` signals.
    """
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"measure_integrated_lufs expects an AudioBuffer, got {type(buf).__name__}."
        )
    if buf.is_silent:
        return -math.inf

    sos = k_weighting_sos(buf.sample_rate)
    filtered_raw = sosfilt(sos, buf.samples.astype(np.float64), axis=0)
    filtered = np.asarray(filtered_raw, dtype=np.float64)
    # Channel weights G_c = 1.0 for both mono (C=1) and stereo (C=2).
    sq_sum: NDArray[np.float64] = np.sum(filtered * filtered, axis=1)

    block_frames = round(0.4 * buf.sample_rate)
    hop_frames = max(1, round(0.1 * buf.sample_rate))

    if buf.num_frames < block_frames:
        z_single = float(np.mean(sq_sum))
        if z_single <= 0.0:
            return -math.inf
        lufs_single = -0.691 + 10.0 * math.log10(z_single)
        return -math.inf if lufs_single <= _ABSOLUTE_GATE_LKFS else lufs_single

    csum = np.empty(buf.num_frames + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq_sum, dtype=np.float64, out=csum[1:])

    starts = np.arange(0, buf.num_frames - block_frames + 1, hop_frames)
    z_blocks = (csum[starts + block_frames] - csum[starts]) / float(block_frames)

    abs_thresh_z = 10.0 ** ((_ABSOLUTE_GATE_LKFS + 0.691) / 10.0)
    mask_abs = z_blocks > abs_thresh_z
    if not bool(np.any(mask_abs)):
        return -math.inf

    z_abs = z_blocks[mask_abs]
    l_abs = -0.691 + 10.0 * np.log10(z_abs)
    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(z_abs))) - 10.0

    mask_rel = l_abs > gamma_r
    if not bool(np.any(mask_rel)):
        return -math.inf

    z_final = float(np.mean(z_abs[mask_rel]))
    if z_final <= 0.0:
        return -math.inf
    result = -0.691 + 10.0 * math.log10(z_final)
    return -math.inf if result <= _ABSOLUTE_GATE_LKFS else result


def measure_true_peak_dbtp(buf: AudioBuffer) -> float:
    """Measure 4x oversampled true-peak amplitude in dBTP."""
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"measure_true_peak_dbtp expects an AudioBuffer, got {type(buf).__name__}."
        )
    if buf.num_frames == 0:
        return -math.inf
    if buf.num_frames == 1:
        peak_1 = buf.peak_linear
        return -math.inf if peak_1 < 1e-12 else 20.0 * math.log10(peak_1)

    upsampled_raw = resample_poly(buf.samples.astype(np.float64), 4, 1, axis=0)
    upsampled = np.asarray(upsampled_raw, dtype=np.float64)
    peak = float(np.max(np.abs(upsampled)))
    if peak < 1e-12:
        return -math.inf
    return 20.0 * math.log10(peak)


def normalize_to_lufs(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    min_gain_db: float = -24.0,
    max_gain_db: float = 18.0,
    max_peak_dbfs: float | None = -1.5,
) -> AudioBuffer:
    """Normalize a non-silent ``AudioBuffer`` toward ``target_lufs`` with gain/peak safety caps."""
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"normalize_to_lufs expects an AudioBuffer, got {type(buf).__name__}."
        )
    target = _require_finite_float(target_lufs, "target_lufs")
    lo = _require_finite_float(min_gain_db, "min_gain_db")
    hi = _require_finite_float(max_gain_db, "max_gain_db")
    if lo > hi:
        raise AudioProcessingError(f"min_gain_db ({lo}) must be <= max_gain_db ({hi}).")

    if buf.is_silent:
        return buf
    measured = measure_integrated_lufs(buf)
    if not math.isfinite(measured) or measured <= _ABSOLUTE_GATE_LKFS:
        return buf

    gain_db = max(lo, min(hi, target - measured))
    if max_peak_dbfs is not None:
        peak_cap = _require_finite_float(max_peak_dbfs, "max_peak_dbfs")
        if math.isfinite(buf.peak_dbfs):
            gain_db = min(gain_db, peak_cap - buf.peak_dbfs)
            gain_db = max(lo, gain_db)

    return buf.apply_gain_db(gain_db)


def normalize_turn_speech(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    mix_channels: int = 1,
    is_error_fallback: bool = False,
    min_gain_db: float = -24.0,
    max_gain_db: float = 18.0,
    max_peak_dbfs: float = -1.5,
) -> AudioBuffer:
    """Stage 1 channel-aware per-turn speech normalization (before pause insertion).

    Subtracts ``MONO_TO_STEREO_LUFS_DELTA`` (~3.0103 dB) when a mono turn is targeting
    a stereo mix so dual-mono upmix lands at exact ``target_lufs``.
    """
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"normalize_turn_speech expects an AudioBuffer, got {type(buf).__name__}."
        )
    if not isinstance(is_error_fallback, bool):
        raise AudioProcessingError(f"is_error_fallback must be a bool, got {is_error_fallback!r}.")
    ch = _require_int(mix_channels, "mix_channels")
    if ch not in (1, 2):
        raise AudioProcessingError(f"mix_channels must be 1 or 2, got {ch!r}.")
    target = _require_finite_float(target_lufs, "target_lufs")
    _require_finite_float(max_peak_dbfs, "max_peak_dbfs")

    if is_error_fallback or buf.is_silent:
        return buf

    effective_target = target - (
        MONO_TO_STEREO_LUFS_DELTA if (ch == 2 and buf.num_channels == 1) else 0.0
    )
    return normalize_to_lufs(
        buf,
        effective_target,
        min_gain_db=min_gain_db,
        max_gain_db=max_gain_db,
        max_peak_dbfs=max_peak_dbfs,
    )


__all__ = [
    "MONO_TO_STEREO_LUFS_DELTA",
    "k_weighting_sos",
    "measure_integrated_lufs",
    "measure_true_peak_dbtp",
    "normalize_to_lufs",
    "normalize_turn_speech",
]
