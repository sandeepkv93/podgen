"""Zero-dependency OpenAI-compatible HTTP TTS provider (/audio/speech)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from podgen.audio.io import load_audio
from podgen.exceptions import (
    AudioProcessingError,
    ConfigurationError,
    TTSSynthesisError,
    VoiceValidationError,
)
from podgen.models import (
    SynthesisRequest,
    SynthesizedAudio,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)
from podgen.tts.base import ProviderCapabilities

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini-tts"
DEFAULT_OPENAI_SAMPLE_RATE = 24000
_OMNIVOICE_DEFAULT_MODEL = "k2-fsa/OmniVoice"

OPENAI_AUTO_VOICES: tuple[str, ...] = (
    "alloy",
    "echo",
    "fable",
    "onyx",
    "nova",
    "shimmer",
)

OPENAI_VOICE_PRESETS: dict[str, VoicePreset] = {
    "alloy": VoicePreset(
        name="alloy",
        instruct="alloy",
        category="neutral",
        description="Balanced, versatile neutral voice",
    ),
    "ash": VoicePreset(
        name="ash",
        instruct="ash",
        category="neutral",
        description="Clear, articulate conversational voice",
    ),
    "coral": VoicePreset(
        name="coral",
        instruct="coral",
        category="neutral",
        description="Warm, approachable host voice",
    ),
    "echo": VoicePreset(
        name="echo",
        instruct="echo",
        category="neutral",
        description="Smooth, steady narrator voice",
    ),
    "fable": VoicePreset(
        name="fable",
        instruct="fable",
        category="neutral",
        description="Expressive storytelling voice",
    ),
    "nova": VoicePreset(
        name="nova",
        instruct="nova",
        category="neutral",
        description="Bright, energetic co-host voice",
    ),
    "onyx": VoicePreset(
        name="onyx",
        instruct="onyx",
        category="neutral",
        description="Deep, authoritative broadcast voice",
    ),
    "sage": VoicePreset(
        name="sage",
        instruct="sage",
        category="neutral",
        description="Calm, thoughtful analytical voice",
    ),
    "shimmer": VoicePreset(
        name="shimmer",
        instruct="shimmer",
        category="neutral",
        description="Crisp, lively conversational voice",
    ),
}


def _decode_audio_bytes(
    raw_bytes: bytes, *, response_format: str
) -> tuple[NDArray[np.float32], int]:
    """Decode audio response bytes to 1-D mono float32 samples and sample rate."""
    if not raw_bytes:
        raise TTSSynthesisError("OpenAI-compatible TTS returned an empty audio response body.")

    arr: NDArray[np.float32]
    sr: int
    try:
        data, sr_raw = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        sr = int(sr_raw)
    except Exception as sf_exc:
        suffix = f".{response_format.lstrip('.')}" if response_format else ".audio"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(raw_bytes)
                tmp_path = Path(tf.name)
            buf = load_audio(tmp_path, mono=True)
            arr = buf.samples[:, 0]
            sr = buf.sample_rate
        except (AudioProcessingError, OSError) as fallback_exc:
            raise TTSSynthesisError(
                f"Failed to decode '{response_format}' audio response from OpenAI-compatible "
                f"TTS server: {sf_exc} (fallback error: {fallback_exc})"
            ) from fallback_exc
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

    if arr.ndim == 2:
        arr = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise TTSSynthesisError(
            f"Expected 1-D or 2-D audio from OpenAI-compatible TTS, got shape {arr.shape}."
        )

    if arr.size == 0:
        raise TTSSynthesisError("Decoded audio from OpenAI-compatible TTS has zero samples.")
    if sr <= 0:
        raise TTSSynthesisError(f"Decoded audio has invalid sample rate: {sr!r}.")
    if not bool(np.all(np.isfinite(arr))):
        raise TTSSynthesisError(
            "Decoded audio from OpenAI-compatible TTS contains non-finite samples (NaN or Inf)."
        )

    return np.ascontiguousarray(arr, dtype=np.float32), sr


class OpenAICompatTTSProvider:
    """Zero-dependency OpenAI-compatible HTTP TTS provider (``POST /audio/speech``).

    Works with OpenAI TTS as well as local/self-hosted OpenAI-compatible servers
    (e.g., Kokoro-FastAPI, Speaches, OpenedAI Speech, vLLM) using only Python stdlib
    ``urllib.request`` and ``soundfile``.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model_id: str | None = None,
        response_format: str = "wav",
        timeout_s: float = 60.0,
        default_voice: str = "alloy",
    ) -> None:
        raw_base = (
            base_url
            if base_url is not None
            else os.environ.get("PODGEN_OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        )
        if not isinstance(raw_base, str) or not raw_base.strip():
            raise ConfigurationError("OpenAICompatTTSProvider 'base_url' must be a non-empty URL.")
        normalized_base = raw_base.strip().rstrip("/")
        if not (normalized_base.startswith("http://") or normalized_base.startswith("https://")):
            raise ConfigurationError(
                f"OpenAICompatTTSProvider 'base_url' must start with http:// or https://, "
                f"got {raw_base!r}."
            )

        if api_key is not None:
            if not isinstance(api_key, str):
                raise ConfigurationError(
                    f"OpenAICompatTTSProvider 'api_key' must be a string, got {type(api_key).__name__}."
                )
            resolved_key = api_key.strip()
        else:
            env_key = (
                os.environ.get("PODGEN_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
            )
            resolved_key = env_key.strip()

        if model_id is not None:
            if not isinstance(model_id, str) or not model_id.strip():
                raise ConfigurationError(
                    "OpenAICompatTTSProvider 'model_id' must be a non-empty string."
                )
            resolved_model = model_id.strip()
        else:
            env_model = (os.environ.get("PODGEN_MODEL") or "").strip()
            if env_model and env_model != _OMNIVOICE_DEFAULT_MODEL:
                resolved_model = env_model
            else:
                resolved_model = DEFAULT_OPENAI_MODEL

        if not isinstance(response_format, str) or not response_format.strip():
            raise ConfigurationError(
                "OpenAICompatTTSProvider 'response_format' must be a non-empty string."
            )
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ConfigurationError(
                f"OpenAICompatTTSProvider 'timeout_s' must be a positive finite number, got {timeout_s!r}."
            )
        if not isinstance(default_voice, str) or not default_voice.strip():
            raise ConfigurationError(
                "OpenAICompatTTSProvider 'default_voice' must be a non-empty string."
            )

        self._base_url = normalized_base
        self._api_key = resolved_key
        self._model_id = resolved_model
        self._response_format = response_format.strip().lower()
        self._timeout_s = float(timeout_s)
        self._default_voice = default_voice.strip()
        self._sample_rate = DEFAULT_OPENAI_SAMPLE_RATE
        self._auto_voice_map: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "openai"

    @property
    def supports_native_speed(self) -> bool:
        return True

    @property
    def sample_rate(self) -> int:
        with self._lock:
            return self._sample_rate

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model_id(self) -> str:
        return self._model_id

    @classmethod
    def is_available(cls) -> bool:
        """Always available (uses only Python stdlib + core PodGen dependencies)."""
        return True

    @classmethod
    def capabilities(cls) -> ProviderCapabilities:
        """Declare commercial-safe MIT OpenAI-compatible HTTP provider capabilities."""
        return ProviderCapabilities(
            commercial_safe=True,
            license_spdx="MIT",
            supported_modes=frozenset({"voice", "design", "auto"}),
            supports_voice_profiles=False,
            supports_nonverbal_tags=False,
            supports_phonemes=False,
            supports_concurrent_synthesis=True,
            prompt_extension=".pt",
        )

    @classmethod
    def select_auto_voice(
        cls,
        speaker_index: int,
        language: str | None = None,
        *,
        denoise: bool = True,
    ) -> VoiceProfile:
        """Deterministically map the ``speaker_index``-th auto speaker to a concrete voice profile."""
        _ = language
        if (
            isinstance(speaker_index, bool)
            or not isinstance(speaker_index, int)
            or speaker_index < 0
        ):
            raise VoiceValidationError(
                f"speaker_index must be a non-negative integer, got {speaker_index!r}."
            )
        voice_id = OPENAI_AUTO_VOICES[speaker_index % len(OPENAI_AUTO_VOICES)]
        return VoiceProfile(
            mode="voice",
            voice_id=voice_id,
            denoise=denoise,
        )

    def cache_fingerprint(self) -> str:
        """Return a stable endpoint fingerprint to isolate caches across base URLs."""
        return f"openai_compat:{self._base_url}"

    def __enter__(self) -> OpenAICompatTTSProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def validate_profile(self, profile: VoiceProfile) -> VoiceProfile:
        """Validate voice mode and preset membership without enforcing OmniVoice vocab."""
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
        if profile.preset is not None and profile.preset not in OPENAI_VOICE_PRESETS:
            raise VoiceValidationError(
                f"Unknown voice preset {profile.preset!r} for provider '{self.name}'. "
                f"Available presets: {', '.join(sorted(OPENAI_VOICE_PRESETS))}."
            )
        return profile

    def _resolve_voice_and_instructions(
        self,
        speaker: str,
        profile: VoiceProfile,
    ) -> tuple[str, str | None, dict[str, str]]:
        self.validate_profile(profile)
        opts = dict(profile.provider_options)

        if profile.mode == "voice":
            assert profile.voice_id is not None
            return profile.voice_id.strip(), opts.get("instructions"), opts

        if profile.mode == "auto":
            with self._lock:
                if speaker not in self._auto_voice_map:
                    idx = len(self._auto_voice_map) % len(OPENAI_AUTO_VOICES)
                    self._auto_voice_map[speaker] = OPENAI_AUTO_VOICES[idx]
                voice_name = self._auto_voice_map[speaker]
            return voice_name, opts.get("instructions"), opts

        # mode == "design"
        if profile.preset is not None:
            return profile.preset, opts.get("instructions"), opts

        voice_name = opts.get("voice") or self._default_voice
        instructions = profile.instruct.strip() if profile.instruct is not None else None
        return voice_name, instructions, opts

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
        """Validate profile and bind speaker to an OpenAI-compatible voice identifier."""
        _ = (anchor_text, anchor_language, anchor_seed, cached_prompt_path, cached_anchor_audio)
        if not isinstance(speaker, str) or not speaker.strip():
            raise VoiceValidationError("speaker must be a non-empty string.")
        voice_name, instructions, opts = self._resolve_voice_and_instructions(speaker, profile)
        return VoiceHandle(
            speaker=speaker,
            provider_name=self.name,
            prompt_key=f"openai:{voice_name}",
            mode=profile.mode,
            payload={
                "voice": voice_name,
                "instructions": instructions,
                "provider_options": opts,
            },
        )

    def _endpoint_url(self) -> str:
        if self._base_url.endswith("/audio/speech"):
            return self._base_url
        return f"{self._base_url}/audio/speech"

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        """Synthesize a single turn via HTTP POST to ``/audio/speech``."""
        if not isinstance(request, SynthesisRequest):
            raise ConfigurationError(
                f"Expected SynthesisRequest instance, got {type(request).__name__}."
            )

        if (
            voice_handle is not None
            and isinstance(voice_handle.payload, dict)
            and isinstance(voice_handle.payload.get("voice"), str)
            and voice_handle.payload["voice"].strip()
        ):
            voice_name = voice_handle.payload["voice"].strip()
            raw_inst = voice_handle.payload.get("instructions")
            instructions = str(raw_inst) if isinstance(raw_inst, str) and raw_inst.strip() else None
            raw_opts = voice_handle.payload.get("provider_options")
            opts = (
                dict(raw_opts)
                if isinstance(raw_opts, dict)
                else dict(request.profile.provider_options)
            )
        else:
            voice_name, instructions, opts = self._resolve_voice_and_instructions(
                request.speaker, request.profile
            )

        response_format = opts.get("response_format", self._response_format).strip().lower()
        payload: dict[str, Any] = {
            "model": opts.get("model", self._model_id),
            "input": request.text,
            "voice": voice_name,
            "response_format": response_format,
            "speed": float(request.speed),
        }
        if instructions:
            payload["instructions"] = instructions
        for opt_k, opt_v in opts.items():
            if opt_k not in {"model", "voice", "response_format", "instructions", "input", "speed"}:
                payload[opt_k] = opt_v

        url = self._endpoint_url()
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "audio/*",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        http_req = urllib.request.Request(
            url,
            data=body_bytes,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(http_req, timeout=self._timeout_s) as resp:
                raw_audio = resp.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            with contextlib.suppress(Exception):
                err_bytes = exc.read()
                detail = err_bytes.decode("utf-8", errors="replace").strip()[:500]
            msg = f"OpenAI-compatible TTS HTTP {exc.code} from '{url}'"
            if detail:
                msg = f"{msg}: {detail}"
            raise TTSSynthesisError(msg) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TTSSynthesisError(
                f"OpenAI-compatible TTS request to '{url}' failed: {exc}"
            ) from exc

        samples, sr = _decode_audio_bytes(raw_audio, response_format=response_format)
        with self._lock:
            self._sample_rate = sr
        return SynthesizedAudio(samples=samples, sample_rate=sr)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        """Not supported because OpenAI-compatible APIs do not persist local voice tensors."""
        _ = (handle, path)
        raise ConfigurationError(
            "OpenAICompatTTSProvider does not support saving voice profile files "
            "(supports_voice_profiles=False)."
        )

    def list_presets(self) -> dict[str, VoicePreset]:
        """Return built-in OpenAI-compatible voice presets."""
        return dict(OPENAI_VOICE_PRESETS)

    def close(self) -> None:
        """No-op cleanup for stateless HTTP requests."""
        return None


__all__ = [
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_OPENAI_SAMPLE_RATE",
    "OPENAI_AUTO_VOICES",
    "OPENAI_VOICE_PRESETS",
    "OpenAICompatTTSProvider",
]
