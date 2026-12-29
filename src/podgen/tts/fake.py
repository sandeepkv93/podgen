"""Deterministic built-in FakeTTSProvider for CPU testing, CI, and fast dry runs."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from podgen.audio.buffer import AudioBuffer
from podgen.audio.io import load_audio
from podgen.exceptions import AudioProcessingError, ConfigurationError, VoiceValidationError
from podgen.models import (
    SynthesisRequest,
    SynthesizedAudio,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)
from podgen.tts.base import ProviderCapabilities
from podgen.tts.text_guard import count_cjk_chars, count_words, is_cjk_text
from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

FAKE_SAMPLE_RATE = 24000
FAKE_PROFILE_SCHEMA_VERSION = 1
_MIN_F0_HZ = 110.0
_MAX_F0_HZ = 260.0
_TARGET_RMS_DBFS = -20.0
_SILENT_PEAK_THRESHOLD = 1e-6


def _voice_spec_for_profile(profile: VoiceProfile, canonical_instruct: str | None) -> str:
    if profile.mode == "design":
        if profile.preset is not None:
            return f"preset:{profile.preset}"
        return f"design:{canonical_instruct or ''}"
    if profile.mode == "clone":
        return f"clone:{profile.ref_audio}"
    if profile.mode == "profile":
        return f"profile:{profile.profile_path}"
    if profile.mode == "voice":
        return f"voice:{profile.voice_id or ''}"
    return "auto"


def _derive_f0_and_fingerprint(speaker: str, voice_spec: str) -> tuple[float, str]:
    digest = hashlib.sha256(f"{speaker}:{voice_spec}".encode()).digest()
    fraction = int.from_bytes(digest[:4], "big") / float(0xFFFFFFFF)
    f0_hz = _MIN_F0_HZ + fraction * (_MAX_F0_HZ - _MIN_F0_HZ)
    return float(round(f0_hz, 4)), digest.hex()[:16]


def _synthesize_formant_speech(
    *,
    text: str,
    f0_hz: float,
    speed: float,
    sample_rate: int = FAKE_SAMPLE_RATE,
) -> NDArray[np.float32]:
    if is_cjk_text(text):
        word_count = max(1, round(count_cjk_chars(text) / 2.0))
    else:
        word_count = max(1, count_words(text))

    duration_s = max(0.25, (word_count * 0.32) / float(speed))
    num_frames = max(1, round(duration_s * sample_rate))
    t = np.arange(num_frames, dtype=np.float64) / float(sample_rate)

    # 3-harmonic formant-band stack strictly in 110..780 Hz (below music ducking bands).
    carrier = (
        1.0 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.45 * np.sin(4.0 * np.pi * f0_hz * t)
        + 0.20 * np.sin(6.0 * np.pi * f0_hz * t)
    )

    # 4 Hz syllable modulation + smooth 60 ms inter-word dips.
    envelope = 0.60 + 0.40 * np.sin(2.0 * np.pi * 4.0 * t)
    if word_count > 1:
        dip_half_frames = max(1, round(0.030 * sample_rate))
        for boundary_idx in range(1, word_count):
            center = round((boundary_idx / float(word_count)) * num_frames)
            start = max(0, center - dip_half_frames)
            end = min(num_frames, center + dip_half_frames)
            if end > start:
                span = end - start
                dip_window = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 2.0, span)))
                envelope[start:end] *= 1.0 - 0.70 * dip_window

    signal = carrier * envelope

    # Smooth 5 ms edge ramps to eliminate clicks.
    edge_frames = min(num_frames // 4, round(0.005 * sample_rate))
    if edge_frames > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, edge_frames)))
        signal[:edge_frames] *= ramp
        signal[-edge_frames:] *= ramp[::-1]

    rms = float(np.sqrt(np.mean(signal**2)))
    if rms > 0.0:
        target_rms = 10.0 ** (_TARGET_RMS_DBFS / 20.0)
        signal = signal * (target_rms / rms)

    return np.ascontiguousarray(np.clip(signal, -0.99, 0.99), dtype=np.float32)


def _load_fake_profile_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise VoiceValidationError(f"Fake voice profile file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VoiceValidationError(
            f"Profile '{path}' is not a valid FakeTTSProvider JSON voice profile: {exc}"
        ) from exc

    if (
        not isinstance(data, dict)
        or data.get("podgen_fake_voice_profile") != FAKE_PROFILE_SCHEMA_VERSION
    ):
        raise VoiceValidationError(
            f"Profile '{path}' is missing valid 'podgen_fake_voice_profile': 1 marker."
        )

    f0_raw = data.get("f0_hz")
    if (
        isinstance(f0_raw, bool)
        or not isinstance(f0_raw, (int, float))
        or not math.isfinite(float(f0_raw))
    ):
        raise VoiceValidationError(f"Profile '{path}' has invalid 'f0_hz': {f0_raw!r}.")
    if float(f0_raw) <= 0.0 or float(f0_raw) > 2000.0:
        raise VoiceValidationError(f"Profile '{path}' has out-of-range 'f0_hz': {f0_raw!r}.")

    fp = data.get("fingerprint")
    if not isinstance(fp, str) or not fp.strip():
        raise VoiceValidationError(f"Profile '{path}' has invalid 'fingerprint'.")

    return data


class FakeTTSProvider:
    """Zero-ML deterministic formant speech provider for tests and dry-run previews."""

    def __init__(self, **_: Any) -> None:
        self.prepare_voice_calls: list[dict[str, Any]] = []
        self.synthesize_calls: list[dict[str, Any]] = []
        self.locked_speakers: set[str] = set()

    @property
    def name(self) -> str:
        return "fake"

    @property
    def supports_native_speed(self) -> bool:
        return True

    @property
    def sample_rate(self) -> int:
        return FAKE_SAMPLE_RATE

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def capabilities(cls) -> ProviderCapabilities:
        """Declare FakeTTSProvider capabilities (commercial-safe MIT test double)."""
        return ProviderCapabilities(
            commercial_safe=True,
            license_spdx="MIT",
            supported_modes=frozenset({"design", "clone", "profile", "auto", "voice"}),
            supports_voice_profiles=True,
            supports_nonverbal_tags=True,
            supports_phonemes=True,
            supports_concurrent_synthesis=True,
            prompt_extension=".pt",
        )

    def validate_profile(self, profile: VoiceProfile) -> VoiceProfile:
        """Validate voice mode, preset membership, and OmniVoice closed-vocabulary instruct."""
        if not isinstance(profile, VoiceProfile):
            raise VoiceValidationError(
                f"Expected VoiceProfile instance, got {type(profile).__name__}."
            )
        caps = self.capabilities()
        if profile.mode not in caps.supported_modes:
            raise VoiceValidationError(
                f"Provider '{self.name}' does not support voice mode {profile.mode!r}; "
                f"supported modes: {', '.join(sorted(caps.supported_modes))}."
            )
        canonical = self._resolve_instruct(profile)
        if profile.instruct is not None and canonical is not None and canonical != profile.instruct:
            return replace(profile, instruct=canonical)
        return profile

    def __enter__(self) -> FakeTTSProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_instruct(self, profile: VoiceProfile) -> str | None:
        if profile.preset is not None:
            if profile.preset not in VOICE_PRESETS:
                raise VoiceValidationError(
                    f"Unknown voice preset {profile.preset!r}. "
                    f"Available presets: {', '.join(sorted(VOICE_PRESETS))}."
                )
            return VOICE_PRESETS[profile.preset].instruct
        if profile.instruct is not None:
            return validate_instruct(profile.instruct)
        return None

    def prepare_voice(
        self,
        speaker: str,
        profile: VoiceProfile,
        *,
        anchor_text: str | None = None,
        anchor_language: str | None = None,
        anchor_seed: int | None = None,
        cached_prompt_path: Path | None = None,
        cached_anchor_audio: tuple[NDArray[np.float32], int] | None = None,
    ) -> VoiceHandle:
        """Validate profile inputs, derive deterministic formant parameters, and track locking."""
        if not isinstance(speaker, str) or not speaker.strip():
            raise VoiceValidationError("speaker must be a non-empty string.")
        if not isinstance(profile, VoiceProfile):
            raise VoiceValidationError(
                f"Expected VoiceProfile instance, got {type(profile).__name__}."
            )

        self.prepare_voice_calls.append(
            {
                "speaker": speaker,
                "mode": profile.mode,
                "preset": profile.preset,
                "instruct": profile.instruct,
                "voice_id": profile.voice_id,
                "ref_audio": profile.ref_audio,
                "profile_path": profile.profile_path,
                "anchor_text": anchor_text,
                "anchor_language": anchor_language,
                "anchor_seed": anchor_seed,
                "cached_prompt_path": cached_prompt_path,
                "has_cached_anchor_audio": cached_anchor_audio is not None,
            }
        )

        canonical_instruct = self._resolve_instruct(profile)

        if profile.mode == "profile":
            assert profile.profile_path is not None
            data = _load_fake_profile_json(profile.profile_path)
            if profile.lock_voice:
                self.locked_speakers.add(speaker)
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"fake:profile:{data['fingerprint']}",
                mode="profile",
                payload=data,
            )

        if profile.mode == "clone":
            assert profile.ref_audio is not None
            if not profile.ref_audio.is_file():
                raise VoiceValidationError(
                    f"Reference audio file not found for speaker '{speaker}': {profile.ref_audio}"
                )
            try:
                ref_buf = load_audio(profile.ref_audio, target_sr=FAKE_SAMPLE_RATE, mono=True)
            except AudioProcessingError as exc:
                raise VoiceValidationError(
                    f"Failed to decode reference audio '{profile.ref_audio}': {exc}"
                ) from exc
            if ref_buf.num_frames == 0 or ref_buf.peak_linear < _SILENT_PEAK_THRESHOLD:
                raise VoiceValidationError(
                    f"Reference audio '{profile.ref_audio}' for speaker '{speaker}' is silent or empty."
                )
            if profile.ref_text is not None and ref_buf.duration_s > 30.0:
                raise VoiceValidationError(
                    f"Reference audio '{profile.ref_audio}' is {ref_buf.duration_s:.1f}s (>30.0s) "
                    "with ref_text; trim reference audio to 3-10s."
                )

        if (
            profile.lock_voice
            and profile.mode in ("design", "auto")
            and cached_prompt_path is not None
            and cached_prompt_path.is_file()
        ):
            data = _load_fake_profile_json(cached_prompt_path)
            self.locked_speakers.add(speaker)
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"fake:{data['fingerprint']}",
                mode=profile.mode,
                payload=data,
                anchor_text=anchor_text,
            )

        voice_spec = _voice_spec_for_profile(profile, canonical_instruct)
        f0_hz, fingerprint = _derive_f0_and_fingerprint(speaker, voice_spec)
        payload: dict[str, Any] = {
            "podgen_fake_voice_profile": FAKE_PROFILE_SCHEMA_VERSION,
            "speaker": speaker,
            "mode": profile.mode,
            "instruct": canonical_instruct,
            "f0_hz": f0_hz,
            "fingerprint": fingerprint,
        }

        anchor_buf: AudioBuffer | None = None
        if (
            profile.lock_voice
            and profile.mode in ("design", "auto")
            and anchor_text is not None
            and anchor_text.strip()
            and cached_anchor_audio is None
        ):
            anchor_samples = _synthesize_formant_speech(
                text=anchor_text.strip(),
                f0_hz=f0_hz,
                speed=1.0,
            )
            anchor_buf = AudioBuffer(samples=anchor_samples, sample_rate=FAKE_SAMPLE_RATE)

        if profile.lock_voice:
            self.locked_speakers.add(speaker)

        return VoiceHandle(
            speaker=speaker,
            provider_name=self.name,
            prompt_key=f"fake:{fingerprint}",
            mode=profile.mode,
            payload=payload,
            anchor_text=anchor_text if anchor_text is not None else profile.ref_text,
            anchor_audio=anchor_buf,
        )

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        """Synthesize deterministic 24 kHz mono float32 formant speech."""
        if not isinstance(request, SynthesisRequest):
            raise ConfigurationError(
                f"Expected SynthesisRequest instance, got {type(request).__name__}."
            )

        canonical_instruct = self._resolve_instruct(request.profile)

        if (
            voice_handle is not None
            and isinstance(voice_handle.payload, dict)
            and "f0_hz" in voice_handle.payload
        ):
            f0_hz = float(voice_handle.payload["f0_hz"])
        else:
            voice_spec = _voice_spec_for_profile(request.profile, canonical_instruct)
            f0_hz, _ = _derive_f0_and_fingerprint(request.speaker, voice_spec)

        self.synthesize_calls.append(
            {
                "speaker": request.speaker,
                "text": request.text,
                "language": request.language,
                "speed": float(request.speed),
                "seed": request.seed,
                "denoise": request.denoise,
                "f0_hz": f0_hz,
                "has_voice_handle": voice_handle is not None,
            }
        )

        samples = _synthesize_formant_speech(
            text=request.text,
            f0_hz=f0_hz,
            speed=float(request.speed),
        )
        return SynthesizedAudio(samples=samples, sample_rate=FAKE_SAMPLE_RATE)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        """Atomically persist a FakeTTSProvider JSON voice profile to disk."""
        if not isinstance(handle, VoiceHandle):
            raise VoiceValidationError(
                f"Expected VoiceHandle instance, got {type(handle).__name__}."
            )
        if not isinstance(handle.payload, dict) or "f0_hz" not in handle.payload:
            raise VoiceValidationError(
                f"VoiceHandle for speaker '{handle.speaker}' has no valid FakeTTSProvider payload."
            )

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{out_path.name}"

        serializable = {
            "podgen_fake_voice_profile": FAKE_PROFILE_SCHEMA_VERSION,
            "speaker": str(handle.payload.get("speaker", handle.speaker)),
            "mode": str(handle.payload.get("mode", handle.mode)),
            "instruct": handle.payload.get("instruct"),
            "f0_hz": float(handle.payload["f0_hz"]),
            "fingerprint": str(handle.payload.get("fingerprint", handle.prompt_key)),
        }

        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(serializable, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()
            raise VoiceValidationError(
                f"Failed to save fake voice profile '{out_path}': {exc}"
            ) from exc

    def list_presets(self) -> dict[str, VoicePreset]:
        """Return all 17 verified built-in voice presets."""
        return dict(VOICE_PRESETS)

    def close(self) -> None:
        """No-op cleanup for FakeTTSProvider."""
        return None


__all__ = ["FAKE_PROFILE_SCHEMA_VERSION", "FAKE_SAMPLE_RATE", "FakeTTSProvider"]
