"""6-stage mastering primitives: compressor, LUFS alignment, zero-phase true-peak limiter, and time-stretch."""

from __future__ import annotations

import contextlib
import math
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal.windows import hann

from podgen.audio.buffer import AudioBuffer, _require_finite_float
from podgen.audio.loudness import (
    _peak_4x_per_frame,
    measure_integrated_lufs,
    measure_true_peak_dbtp,
)
from podgen.exceptions import AudioProcessingError

_EXACT_ENV_MAX_FRAMES: int = 300_000
_RELEASE_CHUNK_FRAMES: int = 65_536
_STREAM_CHUNK_BYTES: int = 1024 * 1024


@dataclass(frozen=True)
class LimiterStats:
    """Summary telemetry from Stage 6 brickwall true-peak limiting.

    ``max_gain_reduction_db`` and ``mean_gain_reduction_db`` are non-negative dB
    attenuations (``0.0`` when no limiting occurred).
    """

    true_peak_dbtp: float
    max_gain_reduction_db: float
    mean_gain_reduction_db: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation (non-finite floats -> None)."""
        return {
            "true_peak_dbtp": float(self.true_peak_dbtp)
            if math.isfinite(self.true_peak_dbtp)
            else None,
            "max_gain_reduction_db": float(self.max_gain_reduction_db)
            if math.isfinite(self.max_gain_reduction_db)
            else None,
            "mean_gain_reduction_db": float(self.mean_gain_reduction_db)
            if math.isfinite(self.mean_gain_reduction_db)
            else None,
        }


def _compute_envelope_follower(
    abs_peak: NDArray[np.float64],
    sample_rate: int,
    attack_ms: float,
    release_ms: float,
) -> NDArray[np.float64]:
    """Compute asymmetric 1-pole exponential peak envelope follower."""
    n = int(abs_peak.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    if n <= _EXACT_ENV_MAX_FRAMES:
        alpha_att = (
            math.exp(-1.0 / ((attack_ms / 1000.0) * sample_rate)) if attack_ms > 0.0 else 0.0
        )
        alpha_rel = (
            math.exp(-1.0 / ((release_ms / 1000.0) * sample_rate)) if release_ms > 0.0 else 0.0
        )
        b_att = 1.0 - alpha_att
        b_rel = 1.0 - alpha_rel
        vals: list[float] = abs_peak.tolist()
        env_list: list[float] = [0.0] * n
        cur = 0.0
        for idx, x_val in enumerate(vals):
            if x_val > cur:
                cur = alpha_att * cur + b_att * x_val
            else:
                cur = alpha_rel * cur + b_rel * x_val
            env_list[idx] = cur
        return np.array(env_list, dtype=np.float64)

    # Sub-millisecond block-rate envelope follower for very long episodes.
    block_len = max(1, round(0.0005 * sample_rate))
    num_blocks = (n + block_len - 1) // block_len
    padded_len = num_blocks * block_len
    padded = np.pad(abs_peak, (0, padded_len - n), mode="edge") if padded_len != n else abs_peak
    block_peaks: NDArray[np.float64] = np.max(padded.reshape(num_blocks, block_len), axis=1)

    dt = float(block_len) / float(sample_rate)
    alpha_att = math.exp(-dt / (attack_ms / 1000.0)) if attack_ms > 0.0 else 0.0
    alpha_rel = math.exp(-dt / (release_ms / 1000.0)) if release_ms > 0.0 else 0.0
    b_att = 1.0 - alpha_att
    b_rel = 1.0 - alpha_rel

    bvals: list[float] = block_peaks.tolist()
    benv: list[float] = [0.0] * num_blocks
    cur = 0.0
    for idx, x_val in enumerate(bvals):
        cur = alpha_att * cur + b_att * x_val if x_val > cur else alpha_rel * cur + b_rel * x_val
        benv[idx] = cur

    centers = (np.arange(num_blocks, dtype=np.float64) + 0.5) * float(block_len)
    return np.interp(np.arange(n, dtype=np.float64), centers, np.array(benv, dtype=np.float64))


def compress_dynamic_range(
    buf: AudioBuffer,
    *,
    threshold_db: float = -18.0,
    ratio: float = 2.5,
    knee_db: float = 6.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    makeup_db: float = 0.0,
) -> AudioBuffer:
    """Apply Stage 3a time-varying soft-knee dynamic range compression."""
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"compress_dynamic_range expects an AudioBuffer, got {type(buf).__name__}."
        )
    thresh = _require_finite_float(threshold_db, "threshold_db")
    rat = _require_finite_float(ratio, "ratio", min_value=1.0)
    knee = _require_finite_float(knee_db, "knee_db", min_value=0.0)
    att = _require_finite_float(attack_ms, "attack_ms", min_value=0.0)
    rel = _require_finite_float(release_ms, "release_ms", min_value=0.0)
    makeup = _require_finite_float(makeup_db, "makeup_db")

    if buf.is_silent or buf.num_frames == 0:
        return buf

    samples_f64 = buf.samples.astype(np.float64)
    abs_peak: NDArray[np.float64] = np.max(np.abs(samples_f64), axis=1)
    env = _compute_envelope_follower(abs_peak, buf.sample_rate, att, rel)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    if knee == 0.0:
        out_db = np.where(env_db <= thresh, env_db, thresh + (env_db - thresh) / rat)
    else:
        half_w = 0.5 * knee
        diff = env_db - thresh
        below = diff < -half_w
        above = diff > half_w
        knee_out = env_db + ((1.0 / rat) - 1.0) * ((diff + half_w) ** 2) / (2.0 * knee)
        above_out = thresh + diff / rat
        out_db = np.where(below, env_db, np.where(above, above_out, knee_out))

    gain_db = (out_db - env_db) + makeup
    gain_lin = np.power(10.0, gain_db / 20.0)
    compressed = (samples_f64 * gain_lin[:, np.newaxis]).astype(np.float32)
    return AudioBuffer(samples=compressed, sample_rate=buf.sample_rate)


def _align_lufs_clamped(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    max_adjustment_db: float = 12.0,
) -> AudioBuffer:
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(f"Expected an AudioBuffer, got {type(buf).__name__}.")
    target = _require_finite_float(target_lufs, "target_lufs")
    max_adj = _require_finite_float(max_adjustment_db, "max_adjustment_db", min_value=0.0)

    if buf.is_silent:
        return buf
    measured = measure_integrated_lufs(buf)
    if not math.isfinite(measured) or measured <= -70.0:
        return buf

    delta_db = max(-max_adj, min(max_adj, target - measured))
    return buf.apply_gain_db(delta_db)


def realign_speech_bus_lufs(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    max_adjustment_db: float = 12.0,
) -> AudioBuffer:
    """Stage 3b pre-mix speech-bus LUFS re-alignment (clamped to ``[-12, +12] dB``)."""
    return _align_lufs_clamped(buf, target_lufs, max_adjustment_db=max_adjustment_db)


def compress_speech_bus(
    buf: AudioBuffer,
    *,
    target_lufs: float | None = None,
    threshold_db: float = -18.0,
    ratio: float = 2.5,
    knee_db: float = 6.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    max_realign_db: float = 12.0,
) -> AudioBuffer:
    """Run Stage 3a compression and optional Stage 3b speech-bus LUFS re-alignment."""
    compressed = compress_dynamic_range(
        buf,
        threshold_db=threshold_db,
        ratio=ratio,
        knee_db=knee_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        makeup_db=0.0,
    )
    if target_lufs is not None:
        return realign_speech_bus_lufs(
            compressed,
            target_lufs,
            max_adjustment_db=max_realign_db,
        )
    return compressed


def align_final_lufs(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    max_adjustment_db: float = 12.0,
) -> AudioBuffer:
    """Stage 5 final integrated LUFS alignment (clamped to ``[-12, +12] dB``)."""
    return _align_lufs_clamped(buf, target_lufs, max_adjustment_db=max_adjustment_db)


def _monotonic_release(
    g_min: NDArray[np.float64],
    *,
    sample_rate: int,
    release_ms: float,
) -> NDArray[np.float64]:
    """Compute exact monotonic release envelope (always <= ``g_min[n]``) with O(1) temp memory.

    Idle regions where ``g_min == 1.0`` follow the closed-form geometric decay
    ``1.0 - (1.0 - cur) * alpha_rel**k`` in vectorized NumPy rather than per-sample Python loops.
    """
    n = int(g_min.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float64)

    alpha_rel = math.exp(-1.0 / ((release_ms / 1000.0) * sample_rate))
    if alpha_rel <= 0.0:
        return np.array(g_min, dtype=np.float64, copy=True)

    active = g_min < 1.0
    if not bool(np.any(active)):
        return np.ones(n, dtype=np.float64)

    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = active
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])

    decay_rate = -math.log(alpha_rel)
    max_tail = min(n, max(1, math.ceil(-math.log(1e-15) / max(decay_rate, 1e-12))))
    decay_table = np.power(alpha_rel, np.arange(1, max_tail + 1, dtype=np.float64))
    one_minus_alpha = 1.0 - alpha_rel

    g_rel = np.ones(n, dtype=np.float64)
    cur = 1.0
    prev_end = 0

    for idx_pair in range(0, len(edges), 2):
        run_start = int(edges[idx_pair])
        run_end = int(edges[idx_pair + 1])

        gap = run_start - prev_end
        if gap > 0 and cur < 1.0:
            tail = min(gap, max_tail)
            g_rel[prev_end : prev_end + tail] = 1.0 - (1.0 - cur) * decay_table[:tail]
            cur = float(g_rel[prev_end + tail - 1]) if tail == gap else 1.0

        for c_start in range(run_start, run_end, _RELEASE_CHUNK_FRAMES):
            c_end = min(run_end, c_start + _RELEASE_CHUNK_FRAMES)
            chunk_in: list[float] = g_min[c_start:c_end].tolist()
            chunk_out: list[float] = [0.0] * len(chunk_in)
            for idx, target_g in enumerate(chunk_in):
                if target_g <= cur:
                    cur = target_g
                else:
                    cur = min(target_g, alpha_rel * cur + one_minus_alpha * target_g)
                chunk_out[idx] = cur
            g_rel[c_start:c_end] = chunk_out

        prev_end = run_end

    trailing_gap = n - prev_end
    if trailing_gap > 0 and cur < 1.0:
        tail = min(trailing_gap, max_tail)
        g_rel[prev_end : prev_end + tail] = 1.0 - (1.0 - cur) * decay_table[:tail]

    return g_rel


def limit_true_peak_with_stats(
    buf: AudioBuffer,
    *,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
    attack_ms: float = 2.0,
    release_ms: float = 80.0,
) -> tuple[AudioBuffer, LimiterStats]:
    """Stage 6 zero-phase centered 4x oversampled lookahead brickwall true-peak limiter with stats.

    Returns ``(limited_buffer, LimiterStats)`` while reusing the 4x true-peak measurement
    so callers do not incur a redundant 4x oversampled resampling pass.
    """
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"limit_true_peak expects an AudioBuffer, got {type(buf).__name__}."
        )
    ceil_db = _require_finite_float(ceiling_dbtp, "ceiling_dbtp")
    la_ms = _require_finite_float(lookahead_ms, "lookahead_ms", min_value=0.0)
    att_ms = _require_finite_float(attack_ms, "attack_ms", min_value=0.0)
    rel_ms = _require_finite_float(release_ms, "release_ms")
    if rel_ms <= 0.0:
        raise AudioProcessingError(f"release_ms must be > 0, got {rel_ms!r}.")

    if buf.is_silent or buf.num_frames == 0:
        peak_sil = buf.peak_linear
        tp_sil = -math.inf if peak_sil < 1e-12 else 20.0 * math.log10(peak_sil)
        return buf, LimiterStats(
            true_peak_dbtp=tp_sil,
            max_gain_reduction_db=0.0,
            mean_gain_reduction_db=0.0,
        )

    effective_ceil_db = ceil_db - 0.002
    ceiling_lin = 10.0 ** (effective_ceil_db / 20.0)
    n = buf.num_frames

    if n == 1:
        peak_1 = buf.peak_linear
        if peak_1 <= ceiling_lin:
            tp_1 = -math.inf if peak_1 < 1e-12 else 20.0 * math.log10(peak_1)
            return buf, LimiterStats(
                true_peak_dbtp=tp_1,
                max_gain_reduction_db=0.0,
                mean_gain_reduction_db=0.0,
            )
        scale = (ceiling_lin * (1.0 - 1e-6)) / peak_1
        out_1 = AudioBuffer(
            samples=(buf.samples.astype(np.float64) * scale).astype(np.float32),
            sample_rate=buf.sample_rate,
        )
        out_peak_1 = out_1.peak_linear
        tp_out_1 = -math.inf if out_peak_1 < 1e-12 else 20.0 * math.log10(out_peak_1)
        gr_1 = max(0.0, -20.0 * math.log10(max(scale, 1e-12)))
        return out_1, LimiterStats(
            true_peak_dbtp=tp_out_1,
            max_gain_reduction_db=gr_1,
            mean_gain_reduction_db=gr_1,
        )

    peak_4x = _peak_4x_per_frame(buf.samples)
    max_peak_4x = float(np.max(peak_4x))
    if max_peak_4x <= ceiling_lin:
        tp_clean = -math.inf if max_peak_4x < 1e-12 else 20.0 * math.log10(max_peak_4x)
        return buf, LimiterStats(
            true_peak_dbtp=tp_clean,
            max_gain_reduction_db=0.0,
            mean_gain_reduction_db=0.0,
        )

    g_inst: NDArray[np.float64] = np.minimum(1.0, ceiling_lin / np.maximum(peak_4x, 1e-12))

    half_l = round((la_ms / 1000.0) * buf.sample_rate)
    if half_l > 0:
        g_min_raw = minimum_filter1d(g_inst, size=2 * half_l + 1, mode="nearest")
        g_min = np.asarray(g_min_raw, dtype=np.float64)
    else:
        g_min = g_inst.copy()

    # Monotonic release: always <= g_min[n] at every sample.
    g_rel = _monotonic_release(g_min, sample_rate=buf.sample_rate, release_ms=rel_ms)

    # Zero-phase centered symmetric attack smoothing with A <= L.
    half_a = min(half_l, round((att_ms / 1000.0) * buf.sample_rate))
    if half_a > 0:
        g_smooth_raw = uniform_filter1d(g_rel, size=2 * half_a + 1, mode="nearest")
        g_smooth = np.minimum(1.0, np.asarray(g_smooth_raw, dtype=np.float64))
    else:
        g_smooth = g_rel

    limited = (buf.samples.astype(np.float64) * g_smooth[:, np.newaxis]).astype(np.float32)
    out = AudioBuffer(samples=limited, sample_rate=buf.sample_rate)

    residual_dbtp = measure_true_peak_dbtp(out)
    trim_factor = 1.0
    final_tp_dbtp = residual_dbtp
    if math.isfinite(residual_dbtp) and residual_dbtp > effective_ceil_db:
        residual_peak = 10.0 ** (residual_dbtp / 20.0)
        trim_factor = (ceiling_lin * (1.0 - 1e-6)) / residual_peak
        trimmed = (out.samples.astype(np.float64) * trim_factor).astype(np.float32)
        out = AudioBuffer(samples=trimmed, sample_rate=buf.sample_rate)
        final_tp_dbtp = residual_dbtp + 20.0 * math.log10(max(trim_factor, 1e-12))

    effective_gain = np.maximum(g_smooth * trim_factor, 1e-12)
    gr_db = np.maximum(0.0, -20.0 * np.log10(effective_gain))
    stats = LimiterStats(
        true_peak_dbtp=final_tp_dbtp,
        max_gain_reduction_db=float(np.max(gr_db)),
        mean_gain_reduction_db=float(np.mean(gr_db)),
    )
    return out, stats


def limit_true_peak(
    buf: AudioBuffer,
    *,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
    attack_ms: float = 2.0,
    release_ms: float = 80.0,
) -> AudioBuffer:
    """Stage 6 zero-phase centered 4x oversampled lookahead brickwall true-peak limiter."""
    return limit_true_peak_with_stats(
        buf,
        ceiling_dbtp=ceiling_dbtp,
        lookahead_ms=lookahead_ms,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )[0]


def master_audio_with_stats(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    ceiling_dbtp: float = -1.0,
    max_adjustment_db: float = 12.0,
    lookahead_ms: float = 5.0,
    attack_ms: float = 2.0,
    release_ms: float = 80.0,
) -> tuple[AudioBuffer, LimiterStats]:
    """Run Stage 5 final LUFS alignment followed by Stage 6 true-peak limiting with telemetry."""
    aligned = align_final_lufs(buf, target_lufs, max_adjustment_db=max_adjustment_db)
    return limit_true_peak_with_stats(
        aligned,
        ceiling_dbtp=ceiling_dbtp,
        lookahead_ms=lookahead_ms,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )


def master_audio(
    buf: AudioBuffer,
    target_lufs: float,
    *,
    ceiling_dbtp: float = -1.0,
    max_adjustment_db: float = 12.0,
    lookahead_ms: float = 5.0,
    attack_ms: float = 2.0,
    release_ms: float = 80.0,
) -> AudioBuffer:
    """Run Stage 5 final LUFS alignment followed by Stage 6 true-peak limiting."""
    return master_audio_with_stats(
        buf,
        target_lufs,
        ceiling_dbtp=ceiling_dbtp,
        max_adjustment_db=max_adjustment_db,
        lookahead_ms=lookahead_ms,
        attack_ms=attack_ms,
        release_ms=release_ms,
    )[0]


def build_atempo_filter_chain(speed: float) -> str:
    """Decompose ``speed`` in ``[0.25, 4.0]`` into chained FFmpeg ``atempo`` filters in ``[0.5, 2.0]``."""
    spd = _require_finite_float(speed, "speed")
    if spd < 0.25 or spd > 4.0:
        raise AudioProcessingError(f"speed must be in [0.25, 4.0], got {spd!r}.")

    factors: list[float] = []
    rem = spd
    while rem > 2.0 + 1e-9:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5 - 1e-9:
        factors.append(0.5)
        rem /= 0.5
    factors.append(max(0.5, min(2.0, rem)))
    return ",".join(f"atempo={round(factor, 6)}" for factor in factors)


def _time_stretch_ffmpeg(
    buf: AudioBuffer,
    speed: float,
    ffmpeg_bin: str,
    *,
    timeout_s: float,
) -> AudioBuffer:
    chain = build_atempo_filter_chain(speed)
    sr = buf.sample_rate
    ch = buf.num_channels
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sr),
        "-ac",
        str(ch),
        "-i",
        "pipe:0",
        "-af",
        chain,
        "-f",
        "f32le",
        "-ar",
        str(sr),
        "-ac",
        str(ch),
        "pipe:1",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain_stdout() -> None:
        if proc.stdout is not None:
            stdout_chunks.append(proc.stdout.read())

    def _drain_stderr() -> None:
        if proc.stderr is not None:
            stderr_chunks.append(proc.stderr.read())

    out_thread = threading.Thread(target=_drain_stdout, daemon=True)
    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    out_thread.start()
    err_thread.start()

    chunk_frames = max(1, _STREAM_CHUNK_BYTES // (4 * ch))
    try:
        if proc.stdin is not None:
            for start in range(0, buf.num_frames, chunk_frames):
                chunk = np.ascontiguousarray(buf.samples[start : start + chunk_frames], dtype="<f4")
                proc.stdin.write(chunk.tobytes())
            proc.stdin.flush()
            proc.stdin.close()
        proc.wait(timeout=timeout_s)
    except (BrokenPipeError, OSError, subprocess.TimeoutExpired) as exc:
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(OSError):
            proc.wait()
        out_thread.join(timeout=5.0)
        err_thread.join(timeout=5.0)
        err_msg = b"".join(stderr_chunks).decode(errors="replace").strip()
        raise AudioProcessingError(f"ffmpeg atempo failed ({exc}): {err_msg}") from exc
    finally:
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        out_thread.join(timeout=5.0)
        err_thread.join(timeout=5.0)

    if proc.returncode != 0:
        err_msg = b"".join(stderr_chunks).decode(errors="replace").strip()
        raise AudioProcessingError(f"ffmpeg atempo exited with code {proc.returncode}: {err_msg}")

    raw_bytes = b"".join(stdout_chunks)
    usable_bytes = len(raw_bytes) - (len(raw_bytes) % (4 * ch))
    if usable_bytes == 0:
        return AudioBuffer(samples=np.zeros((0, ch), dtype=np.float32), sample_rate=sr)
    arr = np.frombuffer(raw_bytes[:usable_bytes], dtype="<f4").reshape(-1, ch)
    return AudioBuffer(samples=arr.astype(np.float32, copy=False), sample_rate=sr)


def _time_stretch_wsola(buf: AudioBuffer, speed: float) -> AudioBuffer:
    """Pure-NumPy WSOLA (40 ms Hann, 10 ms synthesis hop, +-10 ms NCC search)."""
    x = buf.samples.astype(np.float64)
    n, ch = x.shape
    sr = buf.sample_rate
    target_len = max(1, round(float(n) / speed))

    win_len = max(16, round(0.040 * sr))
    if win_len % 2 == 1:
        win_len += 1
    if n < win_len:
        win_len = max(8, (n // 2) * 2)
    syn_hop = max(2, win_len // 4)
    tol = max(1, round(0.010 * sr))

    if n <= win_len or win_len < 8:
        idx = np.linspace(0.0, float(max(0, n - 1)), target_len)
        out_short = np.empty((target_len, ch), dtype=np.float32)
        base_x = np.arange(n, dtype=np.float64)
        for c in range(ch):
            out_short[:, c] = np.interp(idx, base_x, x[:, c]).astype(np.float32)
        return AudioBuffer(samples=out_short, sample_rate=sr)

    win_raw = hann(win_len, sym=False)
    win = np.asarray(win_raw, dtype=np.float64)[:, np.newaxis]
    mono: NDArray[np.float64] = np.mean(x, axis=1)

    pad = win_len + tol
    x_pad = np.pad(x, ((0, pad), (0, 0)), mode="constant")
    mono_pad = np.pad(mono, (0, pad), mode="constant")

    out_buf_len = target_len + win_len
    out = np.zeros((out_buf_len, ch), dtype=np.float64)
    wsum = np.zeros((out_buf_len, 1), dtype=np.float64)

    ana_hop_f = float(syn_hop) * speed
    out_pos = 0
    in_pos = 0
    step_idx = 0

    while out_pos < target_len:
        if step_idx == 0:
            best_in = 0
        else:
            nat_pos = min(n - 1, in_pos + syn_hop)
            nom_pos = min(n - 1, round(float(step_idx) * ana_hop_f))
            ref = mono_pad[nat_pos : nat_pos + win_len]
            ref_energy = float(np.dot(ref, ref))
            s_lo = max(0, nom_pos - tol)
            s_hi = min(n - 1, nom_pos + tol)
            if ref_energy < 1e-12 or s_hi <= s_lo:
                best_in = nom_pos
            else:
                cands = sliding_window_view(mono_pad[s_lo : s_hi + win_len], win_len)
                dots = cands @ ref
                cand_energy = np.sum(cands * cands, axis=1)
                denom = np.sqrt(cand_energy * ref_energy) + 1e-12
                ncc = dots / denom
                best_in = s_lo + int(np.argmax(ncc))

        seg = x_pad[best_in : best_in + win_len]
        out[out_pos : out_pos + win_len] += seg * win
        wsum[out_pos : out_pos + win_len] += win
        in_pos = best_in
        out_pos += syn_hop
        step_idx += 1

    out_trimmed = out[:target_len]
    wsum_trimmed = wsum[:target_len, 0]
    mask = wsum_trimmed > 1e-8
    out_trimmed[mask] /= wsum_trimmed[mask, np.newaxis]
    return AudioBuffer(samples=out_trimmed.astype(np.float32), sample_rate=sr)


def time_stretch(
    buf: AudioBuffer,
    speed: float,
    *,
    prefer_ffmpeg: bool = True,
    timeout_s: float = 120.0,
) -> AudioBuffer:
    """Pitch-preserving time stretch for ``speed`` in ``[0.25, 4.0]``.

    Uses FFmpeg's ``atempo`` filter chain when available and ``prefer_ffmpeg=True``,
    falling back to pure-NumPy WSOLA otherwise.
    """
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"time_stretch expects an AudioBuffer, got {type(buf).__name__}."
        )
    if not isinstance(prefer_ffmpeg, bool):
        raise AudioProcessingError(f"prefer_ffmpeg must be a bool, got {prefer_ffmpeg!r}.")
    spd = _require_finite_float(speed, "speed")
    if spd < 0.25 or spd > 4.0:
        raise AudioProcessingError(f"speed must be in [0.25, 4.0], got {spd!r}.")
    timeout = _require_finite_float(timeout_s, "timeout_s")
    if timeout <= 0.0:
        raise AudioProcessingError(f"timeout_s must be > 0, got {timeout!r}.")

    if abs(spd - 1.0) < 1e-6 or buf.num_frames == 0:
        return buf
    if buf.is_silent:
        target_frames = max(1, round(float(buf.num_frames) / spd))
        return AudioBuffer(
            samples=np.zeros((target_frames, buf.num_channels), dtype=np.float32),
            sample_rate=buf.sample_rate,
        )

    ffmpeg_bin = shutil.which("ffmpeg") if (prefer_ffmpeg and buf.duration_s >= 0.1) else None
    if ffmpeg_bin is not None:
        stretched = _time_stretch_ffmpeg(buf, spd, ffmpeg_bin, timeout_s=timeout)
        if stretched.num_frames > 0:
            return stretched
    return _time_stretch_wsola(buf, spd)


__all__ = [
    "LimiterStats",
    "align_final_lufs",
    "build_atempo_filter_chain",
    "compress_dynamic_range",
    "compress_speech_bus",
    "limit_true_peak",
    "limit_true_peak_with_stats",
    "master_audio",
    "master_audio_with_stats",
    "realign_speech_bus_lufs",
    "time_stretch",
]
