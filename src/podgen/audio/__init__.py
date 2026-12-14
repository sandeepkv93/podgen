"""Pure-NumPy float32 broadcast audio engine package for PodGen v2.0."""

from __future__ import annotations

from podgen.audio.buffer import AudioBuffer, resolve_mix_geometry
from podgen.audio.io import SUPPORTED_EXPORT_FORMATS, export_audio, load_audio
from podgen.audio.loudness import (
    MONO_TO_STEREO_LUFS_DELTA,
    k_weighting_sos,
    measure_integrated_lufs,
    measure_true_peak_dbtp,
    normalize_to_lufs,
    normalize_turn_speech,
)
from podgen.audio.mastering import (
    align_final_lufs,
    build_atempo_filter_chain,
    compress_dynamic_range,
    compress_speech_bus,
    limit_true_peak,
    master_audio,
    realign_speech_bus_lufs,
    time_stretch,
)
from podgen.audio.mixer import (
    MixConfig,
    MixResult,
    SfxAudio,
    TimelineItem,
    TurnAudio,
    apply_ducking,
    compute_ducking_envelope,
    loop_music,
    mix_podcast,
)

__all__ = [
    "MONO_TO_STEREO_LUFS_DELTA",
    "SUPPORTED_EXPORT_FORMATS",
    "AudioBuffer",
    "MixConfig",
    "MixResult",
    "SfxAudio",
    "TimelineItem",
    "TurnAudio",
    "align_final_lufs",
    "apply_ducking",
    "build_atempo_filter_chain",
    "compress_dynamic_range",
    "compress_speech_bus",
    "compute_ducking_envelope",
    "export_audio",
    "k_weighting_sos",
    "limit_true_peak",
    "load_audio",
    "loop_music",
    "master_audio",
    "measure_integrated_lufs",
    "measure_true_peak_dbtp",
    "mix_podcast",
    "normalize_to_lufs",
    "normalize_turn_speech",
    "realign_speech_bus_lufs",
    "resolve_mix_geometry",
    "time_stretch",
]
