"""Non-clashing timeline mixer: speech assembly, ducking, intro/outro, and @sfx."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from podgen.audio.buffer import (
    AudioBuffer,
    _require_finite_float,
    _require_int,
    resolve_mix_geometry,
)
from podgen.audio.loudness import (
    LoudnessMetrics,
    measure_ebu_r128_metrics,
    measure_integrated_lufs,
    normalize_to_lufs,
    normalize_turn_speech,
)
from podgen.audio.mastering import LimiterStats, compress_speech_bus, master_audio_with_stats
from podgen.config import resolve_target_lufs
from podgen.exceptions import AudioProcessingError
from podgen.models import (
    ChannelsOption,
    ChapterItem,
    ChapterMarker,
    PauseItem,
    SampleRateOption,
    SfxMode,
    TurnTiming,
)

logger = logging.getLogger("podgen.audio.mixer")

_VALID_SFX_MODES: frozenset[str] = frozenset({"insert", "overlay"})


@dataclass(frozen=True)
class TurnAudio:
    """Synthesized speech turn ready for mastering and timeline assembly."""

    speaker: str
    buffer: AudioBuffer
    is_error_fallback: bool = False
    turn_index: int | None = None
    line_no: int = 0
    text: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise AudioProcessingError("TurnAudio 'speaker' must be a non-empty string.")
        if not isinstance(self.buffer, AudioBuffer):
            raise AudioProcessingError(
                f"TurnAudio 'buffer' must be an AudioBuffer, got {type(self.buffer).__name__}."
            )
        if not isinstance(self.is_error_fallback, bool):
            raise AudioProcessingError(
                f"TurnAudio 'is_error_fallback' must be a bool, got {self.is_error_fallback!r}."
            )
        if self.turn_index is not None:
            _require_int(self.turn_index, "TurnAudio 'turn_index'", min_value=0)
        _require_int(self.line_no, "TurnAudio 'line_no'", min_value=0)
        if not isinstance(self.text, str):
            raise AudioProcessingError(
                f"TurnAudio 'text' must be a string, got {type(self.text).__name__}."
            )


@dataclass(frozen=True)
class SfxAudio:
    """Loaded sound-effect asset paired with its script gain and mixing mode."""

    buffer: AudioBuffer
    gain_db: float = -6.0
    mode: SfxMode = "insert"

    def __post_init__(self) -> None:
        if not isinstance(self.buffer, AudioBuffer):
            raise AudioProcessingError(
                f"SfxAudio 'buffer' must be an AudioBuffer, got {type(self.buffer).__name__}."
            )
        gain = _require_finite_float(self.gain_db, "SfxAudio 'gain_db'")
        if gain < -60.0 or gain > 12.0:
            raise AudioProcessingError(
                f"SfxAudio 'gain_db' must be in [-60.0, 12.0], got {gain!r}."
            )
        object.__setattr__(self, "gain_db", gain)
        if self.mode not in _VALID_SFX_MODES:
            raise AudioProcessingError(
                f"SfxAudio 'mode' must be 'insert' or 'overlay', got {self.mode!r}."
            )


TimelineItem = TurnAudio | PauseItem | SfxAudio | ChapterItem


@dataclass(frozen=True)
class MixConfig:
    """Configuration for podcast timeline assembly, music mixing, ducking, and mastering."""

    sample_rate: SampleRateOption | int = "auto"
    channels: ChannelsOption | int = "auto"
    target_lufs: float | None = None
    pause_scale: float = 1.0
    speaker_pause_s: float = 0.8
    same_speaker_pause_s: float = 0.3
    chapter_pause_s: float = 2.0
    sfx_gap_s: float = 0.25
    intro_max_s: float = 10.0
    outro_max_s: float = 10.0
    intro_overlap_s: float = 2.0
    outro_overlap_s: float = 2.0
    intro_fade_in_s: float = 0.5
    outro_fade_out_s: float = 2.0
    intro_outro_offset_db: float = -3.0
    bg_music_offset_db: float = -18.0
    bg_fade_s: float = 2.0
    duck_depth_db: float = -10.0
    duck_threshold_db: float = -40.0
    duck_hold_ms: float = 250.0
    duck_attack_ms: float = 120.0
    duck_release_ms: float = 550.0
    ceiling_dbtp: float = -1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "pause_scale",
            _require_finite_float(self.pause_scale, "pause_scale", min_value=0.0),
        )
        object.__setattr__(
            self,
            "speaker_pause_s",
            _require_finite_float(self.speaker_pause_s, "speaker_pause_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "same_speaker_pause_s",
            _require_finite_float(self.same_speaker_pause_s, "same_speaker_pause_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "chapter_pause_s",
            _require_finite_float(self.chapter_pause_s, "chapter_pause_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "sfx_gap_s",
            _require_finite_float(self.sfx_gap_s, "sfx_gap_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "intro_max_s",
            _require_finite_float(self.intro_max_s, "intro_max_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "outro_max_s",
            _require_finite_float(self.outro_max_s, "outro_max_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "intro_overlap_s",
            _require_finite_float(self.intro_overlap_s, "intro_overlap_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "outro_overlap_s",
            _require_finite_float(self.outro_overlap_s, "outro_overlap_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "intro_fade_in_s",
            _require_finite_float(self.intro_fade_in_s, "intro_fade_in_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "outro_fade_out_s",
            _require_finite_float(self.outro_fade_out_s, "outro_fade_out_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "intro_outro_offset_db",
            _require_finite_float(self.intro_outro_offset_db, "intro_outro_offset_db"),
        )
        object.__setattr__(
            self,
            "bg_music_offset_db",
            _require_finite_float(self.bg_music_offset_db, "bg_music_offset_db"),
        )
        object.__setattr__(
            self,
            "bg_fade_s",
            _require_finite_float(self.bg_fade_s, "bg_fade_s", min_value=0.0),
        )
        object.__setattr__(
            self,
            "duck_depth_db",
            _require_finite_float(self.duck_depth_db, "duck_depth_db"),
        )
        object.__setattr__(
            self,
            "duck_threshold_db",
            _require_finite_float(self.duck_threshold_db, "duck_threshold_db"),
        )
        object.__setattr__(
            self,
            "duck_hold_ms",
            _require_finite_float(self.duck_hold_ms, "duck_hold_ms", min_value=0.0),
        )
        object.__setattr__(
            self,
            "duck_attack_ms",
            _require_finite_float(self.duck_attack_ms, "duck_attack_ms", min_value=0.0),
        )
        object.__setattr__(
            self,
            "duck_release_ms",
            _require_finite_float(self.duck_release_ms, "duck_release_ms", min_value=0.0),
        )
        object.__setattr__(
            self,
            "ceiling_dbtp",
            _require_finite_float(self.ceiling_dbtp, "ceiling_dbtp"),
        )


@dataclass(frozen=True)
class MixResult:
    """Mastered podcast output buffer, timed chapter markers, turn timings, and loudness metrics."""

    buffer: AudioBuffer
    chapters: tuple[ChapterMarker, ...]
    integrated_lufs: float
    true_peak_dbtp: float
    target_lufs: float
    speech_start_s: float
    speech_end_s: float
    turns: tuple[TurnTiming, ...] = ()
    limiter_stats: LimiterStats | None = None
    loudness_metrics: LoudnessMetrics | None = None
    speaker_lufs: dict[str, float] = field(default_factory=dict)


def loop_music(
    music: AudioBuffer,
    target_frames: int,
    *,
    crossfade_s: float = 1.5,
) -> AudioBuffer:
    """Loop or trim ``music`` to ``target_frames`` using equal-power cosine crossfades."""
    if not isinstance(music, AudioBuffer):
        raise AudioProcessingError(
            f"loop_music expects an AudioBuffer, got {type(music).__name__}."
        )
    frames = _require_int(target_frames, "target_frames", min_value=0)
    xfade_sec = _require_finite_float(crossfade_s, "crossfade_s", min_value=0.0)

    if frames == 0:
        return AudioBuffer(
            samples=np.zeros((0, music.num_channels), dtype=np.float32),
            sample_rate=music.sample_rate,
        )
    if music.is_silent:
        return AudioBuffer(
            samples=np.zeros((frames, music.num_channels), dtype=np.float32),
            sample_rate=music.sample_rate,
        )
    if music.num_frames >= frames:
        return music.slice_frames(0, frames)

    clip_len = music.num_frames
    sr = music.sample_rate
    xfade_frames = min(round(xfade_sec * sr), clip_len // 4)

    if music.duration_s < 0.2 or xfade_frames <= 1 or clip_len <= 2 * xfade_frames:
        reps = (frames + clip_len - 1) // clip_len
        tiled = np.tile(music.samples, (reps, 1))[:frames, :]
        return AudioBuffer(samples=tiled, sample_rate=sr)

    step = clip_len - xfade_frames
    t = np.linspace(0.0, 1.0, xfade_frames, endpoint=True, dtype=np.float64)[:, np.newaxis]
    fade_out_curve = np.cos(0.5 * np.pi * t)
    fade_in_curve = np.sin(0.5 * np.pi * t)

    src = music.samples.astype(np.float64)
    out = np.zeros((frames + clip_len, music.num_channels), dtype=np.float64)
    out[:clip_len, :] = src

    pos = step
    while pos < frames:
        out[pos : pos + xfade_frames, :] = (
            out[pos : pos + xfade_frames, :] * fade_out_curve
            + src[:xfade_frames, :] * fade_in_curve
        )
        out[pos + xfade_frames : pos + clip_len, :] = src[xfade_frames:, :]
        pos += step

    return AudioBuffer(samples=out[:frames, :].astype(np.float32), sample_rate=sr)


def compute_ducking_envelope(
    speech_bus: AudioBuffer,
    *,
    threshold_db: float = -40.0,
    duck_depth_db: float = -10.0,
    hold_ms: float = 250.0,
    attack_ms: float = 120.0,
    release_ms: float = 550.0,
    frame_ms: float = 10.0,
) -> NDArray[np.float64]:
    """Compute speech-activity ducking envelope (1.0 when idle, ``10**(duck_depth_db/20)`` when active)."""
    if not isinstance(speech_bus, AudioBuffer):
        raise AudioProcessingError(
            f"compute_ducking_envelope expects an AudioBuffer, got {type(speech_bus).__name__}."
        )
    thresh_db = _require_finite_float(threshold_db, "threshold_db")
    depth_db = _require_finite_float(duck_depth_db, "duck_depth_db")
    hold = _require_finite_float(hold_ms, "hold_ms", min_value=0.0)
    att = _require_finite_float(attack_ms, "attack_ms", min_value=0.0)
    rel = _require_finite_float(release_ms, "release_ms", min_value=0.0)
    frm_ms = _require_finite_float(frame_ms, "frame_ms")
    if frm_ms <= 0.0:
        raise AudioProcessingError(f"frame_ms must be > 0, got {frm_ms!r}.")

    n = speech_bus.num_frames
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if speech_bus.is_silent:
        return np.ones((n,), dtype=np.float64)

    sr = speech_bus.sample_rate
    frame_len = max(1, round((frm_ms / 1000.0) * sr))
    num_frames = (n + frame_len - 1) // frame_len

    sq = np.mean(speech_bus.samples.astype(np.float64) ** 2, axis=1)
    padded_len = num_frames * frame_len
    if padded_len != n:
        sq = np.pad(sq, (0, padded_len - n), mode="constant")
    frame_rms = np.sqrt(np.mean(sq.reshape(num_frames, frame_len), axis=1))

    thresh_lin = 10.0 ** (thresh_db / 20.0)
    active: list[bool] = (frame_rms >= thresh_lin).tolist()

    hold_frames = round(hold / frm_ms)
    held: list[bool] = [False] * num_frames
    hold_counter = 0
    for idx, is_act in enumerate(active):
        if is_act:
            hold_counter = hold_frames
            held[idx] = True
        elif hold_counter > 0:
            held[idx] = True
            hold_counter -= 1

    duck_lin = min(1.0, 10.0 ** (depth_db / 20.0))
    dt = float(frame_len) / float(sr)
    alpha_att = math.exp(-dt / (att / 1000.0)) if att > 0.0 else 0.0
    alpha_rel = math.exp(-dt / (rel / 1000.0)) if rel > 0.0 else 0.0

    frame_gains: list[float] = [1.0] * num_frames
    cur = 1.0
    for idx, is_held in enumerate(held):
        target = duck_lin if is_held else 1.0
        if target < cur:
            cur = alpha_att * cur + (1.0 - alpha_att) * target
        else:
            cur = alpha_rel * cur + (1.0 - alpha_rel) * target
        frame_gains[idx] = cur

    centers = (np.arange(num_frames, dtype=np.float64) + 0.5) * float(frame_len)
    return np.interp(
        np.arange(n, dtype=np.float64),
        centers,
        np.array(frame_gains, dtype=np.float64),
    )


def apply_ducking(
    music: AudioBuffer,
    speech_bus: AudioBuffer,
    *,
    threshold_db: float = -40.0,
    duck_depth_db: float = -10.0,
    hold_ms: float = 250.0,
    attack_ms: float = 120.0,
    release_ms: float = 550.0,
    frame_ms: float = 10.0,
) -> AudioBuffer:
    """Multiply ``music`` by the speech-activity ducking envelope computed from ``speech_bus``."""
    if not isinstance(music, AudioBuffer) or not isinstance(speech_bus, AudioBuffer):
        raise AudioProcessingError("apply_ducking requires AudioBuffer inputs.")
    if music.sample_rate != speech_bus.sample_rate:
        raise AudioProcessingError(
            f"Sample rate mismatch in apply_ducking: music={music.sample_rate} vs speech={speech_bus.sample_rate}."
        )
    if music.num_frames != speech_bus.num_frames:
        raise AudioProcessingError(
            f"Frame length mismatch in apply_ducking: music={music.num_frames} vs speech={speech_bus.num_frames}."
        )
    if music.num_frames == 0 or music.is_silent:
        return music

    env = compute_ducking_envelope(
        speech_bus,
        threshold_db=threshold_db,
        duck_depth_db=duck_depth_db,
        hold_ms=hold_ms,
        attack_ms=attack_ms,
        release_ms=release_ms,
        frame_ms=frame_ms,
    )
    ducked = (music.samples.astype(np.float64) * env[:, np.newaxis]).astype(np.float32)
    return AudioBuffer(samples=ducked, sample_rate=music.sample_rate)


def _filter_music_track(buf: AudioBuffer | None, label: str) -> AudioBuffer | None:
    if buf is None:
        return None
    if not isinstance(buf, AudioBuffer):
        raise AudioProcessingError(
            f"{label} must be an AudioBuffer or None, got {type(buf).__name__}."
        )
    if buf.is_silent:
        logger.warning("Skipping empty/silent %s track.", label)
        return None
    return buf


def _shape_outro(
    outro: AudioBuffer,
    *,
    overlap_frames: int,
    fade_out_s: float,
) -> AudioBuffer:
    """Fade outro to -12 dB rel target (-9 dB rel outro) under closing speech, then swell and fade out."""
    n = outro.num_frames
    if n == 0:
        return outro

    sr = outro.sample_rate
    ov_frames = min(n, max(0, overlap_frames))
    rem_frames = n - ov_frames
    swell_s = min(0.5, (float(rem_frames) / float(sr)) / 3.0)
    swell_frames = min(rem_frames, round(swell_s * sr))

    duck_lin = 10.0 ** (-9.0 / 20.0)
    env = np.ones((n,), dtype=np.float64)

    if ov_frames > 0:
        t_in = np.linspace(0.0, 1.0, ov_frames, endpoint=True, dtype=np.float64)
        env[:ov_frames] = duck_lin * 0.5 * (1.0 - np.cos(np.pi * t_in))

    if swell_frames > 0:
        t_sw = np.linspace(0.0, 1.0, swell_frames, endpoint=True, dtype=np.float64)
        start_gain = duck_lin if ov_frames > 0 else 0.0
        env[ov_frames : ov_frames + swell_frames] = start_gain + (1.0 - start_gain) * 0.5 * (
            1.0 - np.cos(np.pi * t_sw)
        )

    shaped_arr = (outro.samples.astype(np.float64) * env[:, np.newaxis]).astype(np.float32)
    shaped = AudioBuffer(samples=shaped_arr, sample_rate=sr)
    return shaped.fade_out(fade_out_s, curve="cosine")


def mix_podcast(
    items: Sequence[TimelineItem],
    *,
    intro_music: AudioBuffer | None = None,
    outro_music: AudioBuffer | None = None,
    background_music: AudioBuffer | None = None,
    config: MixConfig | None = None,
) -> MixResult:
    """Assemble speech turns, pauses, @sfx, and music through the 6-stage broadcast pipeline."""
    if not items:
        raise AudioProcessingError("mix_podcast requires at least one timeline item.")

    cfg = config if config is not None else MixConfig()
    intro_eff = _filter_music_track(intro_music, "intro_music")
    outro_eff = _filter_music_track(outro_music, "outro_music")
    bg_eff = _filter_music_track(background_music, "background_music")

    # Identify active (non-empty, non-silent) SFX items and collect speech buffers.
    speech_buffers: list[AudioBuffer] = []
    active_sfx_indices: set[int] = set()
    active_sfx_buffers: list[AudioBuffer] = []
    for idx, item in enumerate(items):
        if isinstance(item, TurnAudio):
            speech_buffers.append(item.buffer)
        elif isinstance(item, SfxAudio):
            if item.buffer.is_silent:
                logger.warning("Skipping empty/silent @sfx asset at timeline index %d.", idx)
            else:
                active_sfx_indices.add(idx)
                active_sfx_buffers.append(item.buffer)
        elif not isinstance(item, (PauseItem, ChapterItem)):
            raise AudioProcessingError(
                f"Unsupported timeline item at index {idx}: {type(item).__name__}."
            )

    active_assets: list[AudioBuffer | None] = [
        intro_eff,
        outro_eff,
        bg_eff,
        *active_sfx_buffers,
    ]
    mix_sr, mix_channels = resolve_mix_geometry(
        sample_rate=cfg.sample_rate,
        channels=cfg.channels,
        speech_buffers=speech_buffers,
        assets=active_assets,
    )
    target_lufs = resolve_target_lufs(cfg.target_lufs, channels=mix_channels)

    # Stage 1: Channel-aware per-turn speech-first normalization (before pauses).
    norm_turns: dict[int, AudioBuffer] = {}
    for idx, item in enumerate(items):
        if isinstance(item, TurnAudio):
            norm_turns[idx] = normalize_turn_speech(
                item.buffer,
                target_lufs,
                mix_channels=mix_channels,
                is_error_fallback=item.is_error_fallback,
            )

    # Stage 2: Speech-bus timeline assembly at (mix_sr, mix_channels).
    speech_chunks: list[AudioBuffer] = []
    insert_sfx_events: list[tuple[int, AudioBuffer]] = []
    overlay_sfx_events: list[tuple[int, AudioBuffer]] = []
    pending_overlays: list[AudioBuffer] = []
    recorded_turns: list[tuple[TurnAudio, int, int]] = []
    speaker_lufs_samples: dict[str, list[float]] = {}

    cursor_frames = 0
    prev_kind: Literal["none", "turn", "pause", "sfx_insert", "chapter"] = "none"
    prev_speaker: str | None = None
    first_content_seen = False
    pre_chapter_content = False
    declared_chapters: list[tuple[str, int]] = []

    def _append_silence(duration_s: float) -> None:
        nonlocal cursor_frames
        sil = AudioBuffer.silence(duration_s, mix_sr, mix_channels)
        if sil.num_frames > 0:
            speech_chunks.append(sil)
            cursor_frames += sil.num_frames

    for idx, item in enumerate(items):
        if isinstance(item, ChapterItem):
            if first_content_seen and prev_kind not in ("none", "chapter", "pause"):
                _append_silence(cfg.chapter_pause_s * cfg.pause_scale)
            declared_chapters.append((item.title, cursor_frames))
            prev_kind = "chapter"

        elif isinstance(item, PauseItem):
            _append_silence(item.duration_s)
            first_content_seen = True
            prev_kind = "pause"

        elif isinstance(item, TurnAudio):
            if prev_kind == "turn":
                pause_dur = (
                    cfg.same_speaker_pause_s
                    if item.speaker == prev_speaker
                    else cfg.speaker_pause_s
                )
                _append_silence(pause_dur * cfg.pause_scale)
            elif prev_kind == "sfx_insert":
                _append_silence(cfg.sfx_gap_s * cfg.pause_scale)

            for ov_buf in pending_overlays:
                overlay_sfx_events.append((cursor_frames, ov_buf))
            pending_overlays.clear()

            turn_buf = norm_turns[idx].resample(mix_sr).match_channels(mix_channels)
            if turn_buf.num_frames > 0:
                turn_start_frame = cursor_frames
                speech_chunks.append(turn_buf)
                cursor_frames += turn_buf.num_frames
                if not item.is_error_fallback:
                    recorded_turns.append((item, turn_start_frame, cursor_frames))
                    if not turn_buf.is_silent:
                        turn_lufs = measure_integrated_lufs(turn_buf)
                        if math.isfinite(turn_lufs):
                            speaker_lufs_samples.setdefault(item.speaker, []).append(turn_lufs)

            if not declared_chapters:
                pre_chapter_content = True
            first_content_seen = True
            prev_kind = "turn"
            prev_speaker = item.speaker

        elif isinstance(item, SfxAudio):
            if idx not in active_sfx_indices:
                continue

            sfx_prepared = normalize_to_lufs(
                item.buffer.resample(mix_sr).match_channels(mix_channels),
                target_lufs + item.gain_db,
                min_gain_db=-24.0,
                max_gain_db=18.0,
                max_peak_dbfs=-1.5,
            )

            if item.mode == "insert":
                if prev_kind == "turn":
                    _append_silence(cfg.sfx_gap_s * cfg.pause_scale)

                insert_sfx_events.append((cursor_frames, sfx_prepared))
                if sfx_prepared.num_frames > 0:
                    speech_chunks.append(
                        AudioBuffer(
                            samples=np.zeros(
                                (sfx_prepared.num_frames, mix_channels), dtype=np.float32
                            ),
                            sample_rate=mix_sr,
                        )
                    )
                    cursor_frames += sfx_prepared.num_frames

                if not declared_chapters:
                    pre_chapter_content = True
                first_content_seen = True
                prev_kind = "sfx_insert"

            else:
                # mode == "overlay": peek ahead skipping consecutive overlay or silent SFX items.
                next_non_overlay: TimelineItem | None = None
                for look_idx in range(idx + 1, len(items)):
                    candidate = items[look_idx]
                    if isinstance(candidate, SfxAudio) and (
                        candidate.mode == "overlay" or look_idx not in active_sfx_indices
                    ):
                        continue
                    next_non_overlay = candidate
                    break

                if isinstance(next_non_overlay, TurnAudio):
                    pending_overlays.append(sfx_prepared)
                else:
                    overlay_sfx_events.append((cursor_frames, sfx_prepared))
                    if not declared_chapters:
                        pre_chapter_content = True
                    first_content_seen = True

    if pending_overlays:
        for ov_buf in pending_overlays:
            overlay_sfx_events.append((cursor_frames, ov_buf))
        pending_overlays.clear()

    body_frames = cursor_frames
    all_sfx_events = [*insert_sfx_events, *overlay_sfx_events]
    max_sfx_end = max((start + buf.num_frames for start, buf in all_sfx_events), default=0)
    if max_sfx_end > body_frames:
        extra = max_sfx_end - body_frames
        speech_chunks.append(
            AudioBuffer(
                samples=np.zeros((extra, mix_channels), dtype=np.float32),
                sample_rate=mix_sr,
            )
        )
        body_frames = max_sfx_end

    if speech_chunks:
        speech_bus = AudioBuffer.concat(speech_chunks)
    else:
        speech_bus = AudioBuffer.silence(0.0, mix_sr, mix_channels)

    # Stage 3: Speech bus compression (3a) + pre-mix LUFS re-alignment (3b).
    speech_bus = compress_speech_bus(speech_bus, target_lufs=target_lufs)

    # Stage 4: Non-clashing music & @sfx mixing.
    body_arr = speech_bus.samples.astype(np.float64, copy=True)
    for start_frame, sfx_buf in all_sfx_events:
        if sfx_buf.num_frames > 0:
            body_arr[start_frame : start_frame + sfx_buf.num_frames, :] += sfx_buf.samples.astype(
                np.float64
            )

    body_len = speech_bus.num_frames
    body_dur_s = float(body_len) / float(mix_sr)

    intro_ready: AudioBuffer | None = None
    speech_start_frame = 0
    intro_end_frame = 0
    if intro_eff is not None and cfg.intro_max_s > 0.0:
        intro_trimmed = (
            intro_eff.slice_seconds(0.0, cfg.intro_max_s)
            .resample(mix_sr)
            .match_channels(mix_channels)
        )
        if not intro_trimmed.is_silent:
            intro_norm = normalize_to_lufs(
                intro_trimmed,
                target_lufs + cfg.intro_outro_offset_db,
                min_gain_db=-48.0,
                max_gain_db=18.0,
                max_peak_dbfs=-1.5,
            )
            l_intro = intro_norm.num_frames
            l_intro_s = float(l_intro) / float(mix_sr)
            fade_in_s = min(cfg.intro_fade_in_s, l_intro_s / 3.0)
            overlap_intro_s = (
                0.0
                if body_dur_s == 0.0
                else min(cfg.intro_overlap_s, l_intro_s / 2.0, body_dur_s / 2.0)
            )
            overlap_intro_frames = min(l_intro, round(overlap_intro_s * mix_sr))
            speech_start_frame = max(0, l_intro - overlap_intro_frames)
            intro_end_frame = l_intro
            intro_ready = intro_norm.fade_in(fade_in_s, curve="cosine").fade_out(
                float(overlap_intro_frames) / float(mix_sr), curve="cosine"
            )
        else:
            logger.warning("Skipping intro_music because trimmed segment is silent.")

    speech_end_frame = speech_start_frame + body_len

    outro_ready: AudioBuffer | None = None
    outro_start_frame = speech_end_frame
    outro_end_frame = speech_end_frame
    if outro_eff is not None and cfg.outro_max_s > 0.0:
        outro_trimmed = (
            outro_eff.slice_seconds(0.0, cfg.outro_max_s)
            .resample(mix_sr)
            .match_channels(mix_channels)
        )
        if not outro_trimmed.is_silent:
            outro_norm = normalize_to_lufs(
                outro_trimmed,
                target_lufs + cfg.intro_outro_offset_db,
                min_gain_db=-48.0,
                max_gain_db=18.0,
                max_peak_dbfs=-1.5,
            )
            l_outro = outro_norm.num_frames
            l_outro_s = float(l_outro) / float(mix_sr)
            overlap_outro_s = (
                0.0
                if body_dur_s == 0.0
                else min(cfg.outro_overlap_s, l_outro_s / 2.0, body_dur_s / 2.0)
            )
            overlap_outro_frames = min(l_outro, round(overlap_outro_s * mix_sr))
            fade_out_s = min(cfg.outro_fade_out_s, l_outro_s / 2.0)
            outro_start_frame = max(speech_start_frame, speech_end_frame - overlap_outro_frames)
            outro_end_frame = outro_start_frame + l_outro
            outro_ready = _shape_outro(
                outro_norm,
                overlap_frames=overlap_outro_frames,
                fade_out_s=fade_out_s,
            )
        else:
            logger.warning("Skipping outro_music because trimmed segment is silent.")

    bg_ready: AudioBuffer | None = None
    bg_start_frame = intro_end_frame if intro_ready is not None else speech_start_frame
    bg_end_frame = outro_start_frame if outro_ready is not None else speech_end_frame
    if bg_eff is not None and bg_end_frame > bg_start_frame:
        bg_len = bg_end_frame - bg_start_frame
        bg_resampled = bg_eff.resample(mix_sr).match_channels(mix_channels)
        bg_norm = normalize_to_lufs(
            bg_resampled,
            target_lufs + cfg.bg_music_offset_db,
            min_gain_db=-60.0,
            max_gain_db=18.0,
            max_peak_dbfs=-1.5,
        )
        bg_looped = loop_music(bg_norm, bg_len, crossfade_s=1.5)
        bg_win_s = float(bg_len) / float(mix_sr)
        bg_fade_s = min(cfg.bg_fade_s, bg_win_s / 3.0)
        bg_faded = bg_looped.fade_in(bg_fade_s, curve="cosine").fade_out(bg_fade_s, curve="cosine")

        sb_lo = bg_start_frame - speech_start_frame
        sb_hi = bg_end_frame - speech_start_frame
        speech_slice = speech_bus.slice_frames(sb_lo, sb_hi)
        bg_ready = apply_ducking(
            bg_faded,
            speech_slice,
            threshold_db=cfg.duck_threshold_db,
            duck_depth_db=cfg.duck_depth_db,
            hold_ms=cfg.duck_hold_ms,
            attack_ms=cfg.duck_attack_ms,
            release_ms=cfg.duck_release_ms,
        )

    total_frames = max(speech_end_frame, outro_end_frame, intro_end_frame)
    mix_arr = np.zeros((total_frames, mix_channels), dtype=np.float64)

    if body_len > 0:
        mix_arr[speech_start_frame : speech_start_frame + body_len, :] += body_arr
    if intro_ready is not None and intro_ready.num_frames > 0:
        mix_arr[0 : intro_ready.num_frames, :] += intro_ready.samples.astype(np.float64)
    if bg_ready is not None and bg_ready.num_frames > 0:
        mix_arr[bg_start_frame : bg_start_frame + bg_ready.num_frames, :] += (
            bg_ready.samples.astype(np.float64)
        )
    if outro_ready is not None and outro_ready.num_frames > 0:
        mix_arr[outro_start_frame : outro_start_frame + outro_ready.num_frames, :] += (
            outro_ready.samples.astype(np.float64)
        )

    mixed = AudioBuffer(samples=mix_arr.astype(np.float32), sample_rate=mix_sr)

    # Stages 5 & 6: Final integrated LUFS alignment + zero-phase true-peak limiter.
    mastered, limiter_stats = master_audio_with_stats(
        mixed, target_lufs, ceiling_dbtp=cfg.ceiling_dbtp
    )
    loudness_metrics = measure_ebu_r128_metrics(
        mastered, true_peak_dbtp=limiter_stats.true_peak_dbtp
    )
    speaker_lufs: dict[str, float] = {
        spk: float(sum(vals) / len(vals)) for spk, vals in speaker_lufs_samples.items() if vals
    }

    # Build ChapterMarker tuple (all timestamps shifted by +t_speech_start).
    chapters_list: list[ChapterMarker] = []
    if declared_chapters:
        if pre_chapter_content and declared_chapters[0][1] > 0:
            chapters_list.append(
                ChapterMarker(
                    index=0,
                    title="Opening",
                    start_s=float(speech_start_frame) / float(mix_sr),
                    end_s=float(speech_start_frame + declared_chapters[0][1]) / float(mix_sr),
                )
            )
        for ch_idx, (title, start_frame) in enumerate(declared_chapters):
            end_frame = (
                declared_chapters[ch_idx + 1][1]
                if ch_idx + 1 < len(declared_chapters)
                else body_frames
            )
            chapters_list.append(
                ChapterMarker(
                    index=ch_idx + 1,
                    title=title,
                    start_s=float(speech_start_frame + start_frame) / float(mix_sr),
                    end_s=float(speech_start_frame + end_frame) / float(mix_sr),
                )
            )

    turn_timings: tuple[TurnTiming, ...] = tuple(
        TurnTiming(
            turn_index=turn_audio.turn_index if turn_audio.turn_index is not None else seq_idx,
            line_no=turn_audio.line_no,
            speaker=turn_audio.speaker,
            text=turn_audio.text,
            start_s=float(speech_start_frame + rel_start) / float(mix_sr),
            end_s=float(speech_start_frame + rel_end) / float(mix_sr),
            start_frame=speech_start_frame + rel_start,
            end_frame=speech_start_frame + rel_end,
        )
        for seq_idx, (turn_audio, rel_start, rel_end) in enumerate(recorded_turns)
    )

    return MixResult(
        buffer=mastered,
        chapters=tuple(chapters_list),
        integrated_lufs=loudness_metrics.integrated_lufs,
        true_peak_dbtp=limiter_stats.true_peak_dbtp,
        target_lufs=target_lufs,
        speech_start_s=float(speech_start_frame) / float(mix_sr),
        speech_end_s=float(speech_end_frame) / float(mix_sr),
        turns=turn_timings,
        limiter_stats=limiter_stats,
        loudness_metrics=loudness_metrics,
        speaker_lufs=speaker_lufs,
    )


__all__ = [
    "MixConfig",
    "MixResult",
    "SfxAudio",
    "TimelineItem",
    "TurnAudio",
    "apply_ducking",
    "compute_ducking_envelope",
    "loop_music",
    "mix_podcast",
]
