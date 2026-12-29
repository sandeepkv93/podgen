"""In-house ITU-R BS.1770-4 / EBU R128 loudness meter and 4x true-peak measurement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly, sosfilt

from podgen.audio.buffer import AudioBuffer, _require_finite_float, _require_int
from podgen.exceptions import AudioProcessingError

MONO_TO_STEREO_LUFS_DELTA: float = 10.0 * math.log10(2.0)

_MIN_K_WEIGHTING_SR: int = 3365
_ABSOLUTE_GATE_LKFS: float = -70.0
_LRA_RELATIVE_GATE_LU: float = 20.0
_DSP_CHUNK_FRAMES: int = 262_144
_RESAMPLE_4X_PAD: int = 64


def _json_safe_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True)
class LoudnessMetrics:
    """Comprehensive ITU-R BS.1770-4 / EBU R128 loudness and signal statistics."""

    integrated_lufs: float
    loudness_range_lu: float
    max_short_term_lufs: float
    max_momentary_lufs: float
    true_peak_dbtp: float
    dc_offset: float
    crest_factor_db: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation (non-finite floats -> None)."""
        return {
            "integrated_lufs": _json_safe_float(self.integrated_lufs),
            "loudness_range_lu": _json_safe_float(self.loudness_range_lu),
            "max_short_term_lufs": _json_safe_float(self.max_short_term_lufs),
            "max_momentary_lufs": _json_safe_float(self.max_momentary_lufs),
            "true_peak_dbtp": _json_safe_float(self.true_peak_dbtp),
            "dc_offset": _json_safe_float(self.dc_offset),
            "crest_factor_db": _json_safe_float(self.crest_factor_db),
        }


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


def _peak_4x_per_frame(samples: NDArray[np.float32]) -> NDArray[np.float64]:
    """Compute per-frame maximum absolute 4x oversampled amplitude using bounded memory."""
    n, ch = int(samples.shape[0]), int(samples.shape[1])
    if n <= _DSP_CHUNK_FRAMES:
        upsampled_raw = resample_poly(samples.astype(np.float64), 4, 1, axis=0)
        upsampled = np.asarray(upsampled_raw, dtype=np.float64)
        expected_4x = 4 * n
        if upsampled.shape[0] < expected_4x:
            upsampled = np.pad(
                upsampled, ((0, expected_4x - upsampled.shape[0]), (0, 0)), mode="edge"
            )
        elif upsampled.shape[0] > expected_4x:
            upsampled = upsampled[:expected_4x, :]
        return np.asarray(
            np.max(np.abs(upsampled.reshape(n, 4, ch)), axis=(1, 2)), dtype=np.float64
        )

    peak_4x = np.empty(n, dtype=np.float64)
    for start in range(0, n, _DSP_CHUNK_FRAMES):
        end = min(n, start + _DSP_CHUNK_FRAMES)
        chunk_len = end - start
        lo = max(0, start - _RESAMPLE_4X_PAD)
        hi = min(n, end + _RESAMPLE_4X_PAD)
        up_raw = resample_poly(samples[lo:hi].astype(np.float64), 4, 1, axis=0)
        up = np.asarray(up_raw, dtype=np.float64)
        trim_l = 4 * (start - lo)
        trim_r = trim_l + 4 * chunk_len
        if up.shape[0] < trim_r:
            up = np.pad(up, ((0, trim_r - up.shape[0]), (0, 0)), mode="edge")
        valid = up[trim_l:trim_r, :]
        peak_4x[start:end] = np.max(np.abs(valid.reshape(chunk_len, 4, ch)), axis=(1, 2))
    return peak_4x


def _k_weighted_sq_sum(buf: AudioBuffer) -> NDArray[np.float64]:
    """Compute per-frame channel-summed squared K-weighted signal in bounded memory."""
    sos = k_weighting_sos(buf.sample_rate)
    # Channel weights G_c = 1.0 for both mono (C=1) and stereo (C=2).
    if buf.num_frames <= _DSP_CHUNK_FRAMES:
        filtered_raw = sosfilt(sos, buf.samples.astype(np.float64), axis=0)
        filtered = np.asarray(filtered_raw, dtype=np.float64)
        return np.asarray(np.sum(filtered * filtered, axis=1), dtype=np.float64)

    sq_sum = np.empty(buf.num_frames, dtype=np.float64)
    zi = np.zeros((sos.shape[0], 2, buf.num_channels), dtype=np.float64)
    for start in range(0, buf.num_frames, _DSP_CHUNK_FRAMES):
        end = min(buf.num_frames, start + _DSP_CHUNK_FRAMES)
        filt_chunk, zi = sosfilt(sos, buf.samples[start:end].astype(np.float64), axis=0, zi=zi)
        filt_arr = np.asarray(filt_chunk, dtype=np.float64)
        sq_sum[start:end] = np.sum(filt_arr * filt_arr, axis=1)
    return sq_sum


def _integrated_lufs_from_blocks(z_blocks: NDArray[np.float64]) -> float:
    """Apply BS.1770-4 absolute (-70 LKFS) and relative (-10 LU) gating to 400 ms block powers."""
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


def _measure_dc_offset(buf: AudioBuffer) -> float:
    """Return maximum absolute per-channel DC offset in bounded memory."""
    if buf.num_frames == 0:
        return 0.0
    if buf.num_frames <= _DSP_CHUNK_FRAMES:
        return float(np.max(np.abs(np.mean(buf.samples.astype(np.float64), axis=0))))
    ch_sum = np.zeros(buf.num_channels, dtype=np.float64)
    for start in range(0, buf.num_frames, _DSP_CHUNK_FRAMES):
        end = min(buf.num_frames, start + _DSP_CHUNK_FRAMES)
        ch_sum += np.sum(buf.samples[start:end].astype(np.float64), axis=0)
    return float(np.max(np.abs(ch_sum / float(buf.num_frames))))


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

    sq_sum = _k_weighted_sq_sum(buf)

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
    return _integrated_lufs_from_blocks(z_blocks)


def measure_ebu_r128_metrics(
    buf: AudioBuffer,
    *,
    true_peak_dbtp: float | None = None,
) -> LoudnessMetrics:
    """Measure full ITU-R BS.1770-4 / EBU R128 / EBU Tech 3342 metrics in a single K-weight pass.

    If ``true_peak_dbtp`` is provided (for instance from ``limit_true_peak_with_stats``),
    skips redundant 4x oversampled true-peak resampling.
    """
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"measure_ebu_r128_metrics expects an AudioBuffer, got {type(buf).__name__}."
        )
    if true_peak_dbtp is not None:
        if isinstance(true_peak_dbtp, bool) or not isinstance(true_peak_dbtp, (int, float)):
            raise AudioProcessingError(
                f"true_peak_dbtp must be a real number or None, got {true_peak_dbtp!r}."
            )
        tp_dbtp = float(true_peak_dbtp)
        if math.isnan(tp_dbtp) or tp_dbtp == math.inf:
            raise AudioProcessingError(
                f"true_peak_dbtp cannot be NaN or +inf, got {true_peak_dbtp!r}."
            )
    else:
        tp_dbtp = measure_true_peak_dbtp(buf)

    dc_offset = _measure_dc_offset(buf)

    if buf.is_silent:
        return LoudnessMetrics(
            integrated_lufs=-math.inf,
            loudness_range_lu=0.0,
            max_short_term_lufs=-math.inf,
            max_momentary_lufs=-math.inf,
            true_peak_dbtp=tp_dbtp,
            dc_offset=dc_offset,
            crest_factor_db=0.0,
        )

    peak_db = buf.peak_dbfs
    rms_db = buf.rms_dbfs
    crest_factor_db = (
        max(0.0, peak_db - rms_db) if (math.isfinite(peak_db) and math.isfinite(rms_db)) else 0.0
    )

    sq_sum = _k_weighted_sq_sum(buf)
    csum = np.empty(buf.num_frames + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq_sum, dtype=np.float64, out=csum[1:])

    hop_frames = max(1, round(0.1 * buf.sample_rate))
    m_block_frames = round(0.4 * buf.sample_rate)
    s_block_frames = round(3.0 * buf.sample_rate)

    if buf.num_frames < m_block_frames:
        z_single = float(np.mean(sq_sum))
        if z_single <= 0.0:
            integrated_lufs = -math.inf
            max_momentary_lufs = -math.inf
        else:
            lufs_single = -0.691 + 10.0 * math.log10(z_single)
            integrated_lufs = -math.inf if lufs_single <= _ABSOLUTE_GATE_LKFS else lufs_single
            max_momentary_lufs = lufs_single if z_single > 1e-15 else -math.inf
    else:
        m_starts = np.arange(0, buf.num_frames - m_block_frames + 1, hop_frames)
        z_m = (csum[m_starts + m_block_frames] - csum[m_starts]) / float(m_block_frames)
        integrated_lufs = _integrated_lufs_from_blocks(z_m)
        max_z_m = float(np.max(z_m))
        max_momentary_lufs = -math.inf if max_z_m <= 1e-15 else -0.691 + 10.0 * math.log10(max_z_m)

    if buf.num_frames < s_block_frames:
        z_all = float(csum[-1]) / float(buf.num_frames)
        max_short_term_lufs = -math.inf if z_all <= 1e-15 else -0.691 + 10.0 * math.log10(z_all)
        loudness_range_lu = 0.0
    else:
        s_starts = np.arange(0, buf.num_frames - s_block_frames + 1, hop_frames)
        z_s = (csum[s_starts + s_block_frames] - csum[s_starts]) / float(s_block_frames)
        max_z_s = float(np.max(z_s))
        max_short_term_lufs = -math.inf if max_z_s <= 1e-15 else -0.691 + 10.0 * math.log10(max_z_s)

        abs_thresh_z = 10.0 ** ((_ABSOLUTE_GATE_LKFS + 0.691) / 10.0)
        mask_abs_s = z_s > abs_thresh_z
        if int(np.count_nonzero(mask_abs_s)) < 2:
            loudness_range_lu = 0.0
        else:
            z_s_abs = z_s[mask_abs_s]
            l_s_abs = -0.691 + 10.0 * np.log10(z_s_abs)
            gamma_r_lra = (
                -0.691 + 10.0 * math.log10(float(np.mean(z_s_abs))) - _LRA_RELATIVE_GATE_LU
            )
            l_s_rel = l_s_abs[l_s_abs > gamma_r_lra]
            if l_s_rel.size < 2:
                loudness_range_lu = 0.0
            else:
                p10, p95 = np.percentile(l_s_rel, [10.0, 95.0])
                loudness_range_lu = max(0.0, float(p95 - p10))

    return LoudnessMetrics(
        integrated_lufs=integrated_lufs,
        loudness_range_lu=loudness_range_lu,
        max_short_term_lufs=max_short_term_lufs,
        max_momentary_lufs=max_momentary_lufs,
        true_peak_dbtp=tp_dbtp,
        dc_offset=dc_offset,
        crest_factor_db=crest_factor_db,
    )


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

    n = buf.num_frames
    if n <= _DSP_CHUNK_FRAMES:
        upsampled_raw = resample_poly(buf.samples.astype(np.float64), 4, 1, axis=0)
        upsampled = np.asarray(upsampled_raw, dtype=np.float64)
        peak = float(np.max(np.abs(upsampled)))
    else:
        peak = 0.0
        for start in range(0, n, _DSP_CHUNK_FRAMES):
            end = min(n, start + _DSP_CHUNK_FRAMES)
            lo = max(0, start - _RESAMPLE_4X_PAD)
            hi = min(n, end + _RESAMPLE_4X_PAD)
            up_raw = resample_poly(buf.samples[lo:hi].astype(np.float64), 4, 1, axis=0)
            up = np.asarray(up_raw, dtype=np.float64)
            trim_l = 4 * (start - lo)
            trim_r = min(up.shape[0], trim_l + 4 * (end - start))
            chunk_peak = float(np.max(np.abs(up[trim_l:trim_r])))
            if chunk_peak > peak:
                peak = chunk_peak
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
    "LoudnessMetrics",
    "k_weighting_sos",
    "measure_ebu_r128_metrics",
    "measure_integrated_lufs",
    "measure_true_peak_dbtp",
    "normalize_to_lufs",
    "normalize_turn_speech",
]
