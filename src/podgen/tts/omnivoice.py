"""OmniVoice TTS provider with lazy imports, DI seam, Anchor-and-Clone, and 9 upstream mitigations."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import inspect
import logging
import os
import random
import sys
import uuid
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from podgen.audio.buffer import AudioBuffer
from podgen.audio.io import load_audio
from podgen.exceptions import (
    AudioProcessingError,
    ConfigurationError,
    MissingDependencyError,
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
from podgen.tts.text_guard import (
    CALIBRATION_PHRASES,
    chunk_long_text,
    has_leading_cmu_bracket,
    has_short_nonverbal_tag,
    normalize_language_code,
)
from podgen.tts.voice_design import (
    VOICE_PRESETS,
    adapt_instruct_for_language,
    validate_instruct,
)

logger = logging.getLogger("podgen.tts.omnivoice")

REF_AUDIO_SAMPLE_RATE = 24000
TRAILING_SILENCE_SAMPLES = 4800  # 200 ms = 5 * hop_length (960) for k2-fsa/OmniVoice#256
CHUNK_PAUSE_S = 0.180
CHUNK_FADE_S = 0.015
MIN_ANCHOR_DURATION_S = 1.5
MAX_ANCHOR_WARN_DURATION_S = 16.0
MAX_REF_AUDIO_WARN_DURATION_S = 20.0
MAX_REF_AUDIO_WITH_TEXT_DURATION_S = 30.0
SILENT_PEAK_THRESHOLD = 1e-6
FAKE_PROFILE_SNIFF_BYTES = 128

_VALID_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "xpu", "mps", "cpu"})
_VALID_DTYPES: frozenset[str] = frozenset({"auto", "float16", "bfloat16", "float32"})
_TN_REQUIRED_LANGUAGES: frozenset[str] = frozenset({"en", "zh"})


@runtime_checkable
class OmniVoiceModelProtocol(Protocol):
    """Dependency-injection protocol matching the runtime OmniVoice model surface."""

    sampling_rate: int
    device: Any

    def generate(self, text: str | list[str], **kwargs: Any) -> list[NDArray[np.float32]]: ...

    def create_voice_clone_prompt(
        self,
        ref_audio: str | tuple[NDArray[np.float32], int],
        ref_text: str | None = None,
        preprocess_prompt: bool = True,
    ) -> Any: ...

    def supported_language_ids(self) -> set[str]: ...

    def supported_language_names(self) -> set[str]: ...


def _import_torch() -> Any:
    """Import ``torch`` lazily after setting CUDA expandable allocator hygiene (#199)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    return torch


def resolve_device_and_dtype(
    device: str = "auto",
    dtype: str = "auto",
    *,
    torch_module: Any = None,
) -> tuple[str, str]:
    """Resolve accelerator device and dtype enforcing k2-fsa/OmniVoice#172 safety rules."""
    if not isinstance(device, str) or device.strip().lower() not in _VALID_DEVICES:
        raise ConfigurationError(
            f"Invalid device {device!r}; expected one of {sorted(_VALID_DEVICES)}."
        )
    if not isinstance(dtype, str) or dtype.strip().lower() not in _VALID_DTYPES:
        raise ConfigurationError(
            f"Invalid dtype {dtype!r}; expected one of {sorted(_VALID_DTYPES)}."
        )

    dev = device.strip().lower()
    dt = dtype.strip().lower()

    if dev == "auto":
        t_mod = torch_module if torch_module is not None else _import_torch()
        cuda_mod = getattr(t_mod, "cuda", None)
        xpu_mod = getattr(t_mod, "xpu", None)
        backends_mod = getattr(t_mod, "backends", None)
        mps_mod = getattr(backends_mod, "mps", None) if backends_mod is not None else None

        if cuda_mod is not None and bool(cuda_mod.is_available()):
            resolved_device = "cuda"
        elif xpu_mod is not None and bool(xpu_mod.is_available()):
            resolved_device = "xpu"
        elif mps_mod is not None and bool(mps_mod.is_available()):
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = dev

    if dt == "auto":
        resolved_dtype = "float16" if resolved_device in {"cuda", "xpu"} else "float32"
    else:
        if resolved_device == "cpu" and dt == "float16":
            raise ConfigurationError(
                "float16 is not supported on CPU; use --dtype float32 or --dtype auto."
            )
        if resolved_device == "mps" and dt == "float16":
            logger.warning(
                "Using explicit float16 on MPS can cause NaNs or instability "
                "(k2-fsa/OmniVoice#172); float32 is recommended."
            )
        resolved_dtype = dt

    return resolved_device, resolved_dtype


def _requires_tn_package(language: str | None) -> bool:
    if language is None or not language.strip():
        return True
    norm = normalize_language_code(language)
    return norm in _TN_REQUIRED_LANGUAGES


def _check_tn_available(language: str | None) -> None:
    if not _requires_tn_package(language):
        return
    if importlib.util.find_spec("tn") is None:
        raise MissingDependencyError(
            "normalize_text=True requires the 'tn' (WeTextProcessing) package for "
            "English and Chinese text normalization. Install with: "
            "'pip install \"podgen[tn]\"' or 'uv sync --extra tn'. "
            "On macOS Apple Silicon (arm64), install pynini via conda first: "
            "'conda install -c conda-forge pynini'."
        )


def _assert_not_fake_profile(path: Path) -> None:
    if not path.is_file():
        raise VoiceValidationError(f"Voice profile file not found: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise VoiceValidationError(f"Cannot access voice profile '{path}': {exc}") from exc
    if size <= 0:
        raise VoiceValidationError(f"Voice profile '{path}' is empty.")

    try:
        with path.open("rb") as fh:
            header = fh.read(FAKE_PROFILE_SNIFF_BYTES)
    except OSError as exc:
        raise VoiceValidationError(f"Failed to read voice profile '{path}': {exc}") from exc

    stripped = header.lstrip()
    if stripped.startswith(b"{") and b"podgen_fake_voice_profile" in stripped:
        raise VoiceValidationError(
            f"Profile '{path}' was generated by FakeTTSProvider and cannot be loaded "
            "by OmniVoiceProvider. Recreate it with '--provider omnivoice'."
        )


def _is_cuda_oom_error(exc: BaseException) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
            return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _coerce_waveform_1d(raw: Any) -> NDArray[np.float32]:
    item: Any
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise TTSSynthesisError("OmniVoice generate() returned an empty audio list.")
        item = raw[0]
    else:
        item = raw

    if hasattr(item, "detach") and hasattr(item, "cpu"):
        item = item.detach().cpu().numpy()

    arr = np.asarray(item, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[0] == 1:
            arr = arr[0, :]
        else:
            raise TTSSynthesisError(
                f"Expected mono waveform from OmniVoice, got shape {arr.shape}."
            )
    elif arr.ndim != 1:
        raise TTSSynthesisError(
            f"Expected 1-D or mono 2-D waveform from OmniVoice, got shape {arr.shape}."
        )

    if arr.size == 0:
        raise TTSSynthesisError("OmniVoice generate() returned an empty waveform.")
    if not bool(np.all(np.isfinite(arr))):
        raise TTSSynthesisError("OmniVoice generate() returned non-finite samples (NaN or Inf).")
    return np.ascontiguousarray(arr, dtype=np.float32)


_T = TypeVar("_T")


def _call_with_matching_kwargs(fn: Callable[..., _T], kwargs: dict[str, Any]) -> _T:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return fn(**accepted)


class OmniVoiceProvider:
    """OmniVoice TTS provider with Anchor-and-Clone locking and upstream bug mitigations."""

    def __init__(
        self,
        *,
        model_id: str = "k2-fsa/OmniVoice",
        device: str = "auto",
        dtype: str = "auto",
        asr_model: str | None = None,
        asr_device: str | None = None,
        num_step: int = 32,
        guidance_scale: float = 2.0,
        normalize_text: bool = False,
        model: OmniVoiceModelProtocol | None = None,
        model_loader: Callable[..., OmniVoiceModelProtocol] | None = None,
        prompt_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ConfigurationError("model_id must be a non-empty string.")
        if not isinstance(device, str) or device.strip().lower() not in _VALID_DEVICES:
            raise ConfigurationError(
                f"Invalid device {device!r}; expected one of {sorted(_VALID_DEVICES)}."
            )
        if not isinstance(dtype, str) or dtype.strip().lower() not in _VALID_DTYPES:
            raise ConfigurationError(
                f"Invalid dtype {dtype!r}; expected one of {sorted(_VALID_DTYPES)}."
            )

        self._model_id = model_id.strip()
        self._device = device.strip().lower()
        self._dtype = dtype.strip().lower()
        if self._device != "auto":
            resolve_device_and_dtype(self._device, self._dtype)
        self._asr_model = asr_model
        self._asr_device = asr_device
        self._num_step = int(num_step)
        self._guidance_scale = float(guidance_scale)
        self._normalize_text = bool(normalize_text)
        self._model: OmniVoiceModelProtocol | None = model
        self._model_loader = model_loader
        self._prompt_loader = prompt_loader
        self._using_injected_model = model is not None or model_loader is not None
        self._resolved_device: str | None = (
            str(getattr(model, "device", "")) if model is not None else None
        )

    @property
    def name(self) -> str:
        return "omnivoice"

    @property
    def supports_native_speed(self) -> bool:
        return True

    @property
    def sample_rate(self) -> int:
        if self._model is not None:
            sr = getattr(self._model, "sampling_rate", REF_AUDIO_SAMPLE_RATE)
            if isinstance(sr, int) and not isinstance(sr, bool) and sr > 0:
                return sr
        return REF_AUDIO_SAMPLE_RATE

    @classmethod
    def is_available(cls) -> bool:
        """Probe dependency availability via ``find_spec`` without importing ``torch``."""
        return (
            importlib.util.find_spec("omnivoice") is not None
            and importlib.util.find_spec("torch") is not None
        )

    @classmethod
    def capabilities(cls) -> ProviderCapabilities:
        """Declare OmniVoice capabilities and upstream CC-BY-NC-4.0 license metadata."""
        return ProviderCapabilities(
            commercial_safe=False,
            license_spdx="CC-BY-NC-4.0",
            supported_modes=frozenset({"design", "clone", "profile", "auto"}),
            supports_voice_profiles=True,
            supports_nonverbal_tags=True,
            supports_phonemes=True,
            supports_concurrent_synthesis=False,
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
        canonical = self._resolve_profile_instruct(profile)
        if profile.instruct is not None and canonical is not None and canonical != profile.instruct:
            return replace(profile, instruct=canonical)
        return profile

    def __enter__(self) -> OmniVoiceProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextlib.contextmanager
    def _inference_mode_ctx(self) -> Iterator[None]:
        torch_mod = sys.modules.get("torch")
        if (
            torch_mod is None
            and not self._using_injected_model
            and importlib.util.find_spec("torch") is not None
        ):
            torch_mod = _import_torch()
        if torch_mod is not None and hasattr(torch_mod, "inference_mode"):
            with torch_mod.inference_mode():
                yield
            return
        yield

    def _cuda_empty_cache(self) -> None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None:
            return
        is_cuda = (self._resolved_device or "").startswith("cuda")
        if not is_cuda:
            with contextlib.suppress(Exception):
                is_cuda = bool(cuda_mod.is_available())
        if is_cuda and hasattr(cuda_mod, "empty_cache"):
            with contextlib.suppress(Exception):
                cuda_mod.empty_cache()

    def _apply_seed(self, seed: int | None) -> None:
        if seed is None:
            return
        s = int(seed) & 0x7FFFFFFF
        random.seed(s)
        np.random.seed(s)
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            if hasattr(torch_mod, "manual_seed"):
                torch_mod.manual_seed(s)
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None:
                with contextlib.suppress(Exception):
                    if bool(cuda_mod.is_available()) and hasattr(cuda_mod, "manual_seed_all"):
                        cuda_mod.manual_seed_all(s)

    def _ensure_model(self) -> OmniVoiceModelProtocol:
        if self._model is not None:
            return self._model

        if self._model_loader is not None:
            if self._device != "auto":
                resolve_device_and_dtype(self._device, self._dtype)
            loader_kwargs: dict[str, Any] = {
                "model_id": self._model_id,
                "device": self._device,
                "dtype": self._dtype,
                "asr_model": self._asr_model,
                "asr_device": self._asr_device,
            }
            loaded_model = _call_with_matching_kwargs(self._model_loader, loader_kwargs)
            self._model = loaded_model
            dev = getattr(loaded_model, "device", None)
            self._resolved_device = str(dev) if dev is not None else self._device
            return loaded_model

        if not self.is_available():
            raise MissingDependencyError(
                "OmniVoiceProvider requires 'omnivoice' and 'torch'. "
                "Install with: 'pip install \"podgen[omnivoice]\"' or 'uv sync --extra omnivoice'."
            )

        torch_mod = _import_torch()
        resolved_device, resolved_dtype = resolve_device_and_dtype(
            self._device, self._dtype, torch_module=torch_mod
        )
        self._resolved_device = resolved_device

        from omnivoice import OmniVoice

        torch_dtype = getattr(torch_mod, resolved_dtype)
        load_kwargs: dict[str, Any] = {
            "device_map": resolved_device,
            "dtype": torch_dtype,
        }
        if self._asr_model is not None:
            load_kwargs["asr_model"] = self._asr_model
        if self._asr_device is not None:
            load_kwargs["asr_device"] = self._asr_device

        self._model = OmniVoice.from_pretrained(self._model_id, **load_kwargs)
        return self._model

    def _load_prompt_file(self, path: Path) -> Any:
        _assert_not_fake_profile(path)
        if self._prompt_loader is not None:
            try:
                return self._prompt_loader(path)
            except VoiceValidationError:
                raise
            except Exception as exc:
                raise VoiceValidationError(f"Failed to load voice profile '{path}': {exc}") from exc

        if not self.is_available():
            raise MissingDependencyError(
                "Loading OmniVoice '.pt' profiles requires 'omnivoice' and 'torch'. "
                "Install with: 'pip install \"podgen[omnivoice]\"' or 'uv sync --extra omnivoice'."
            )

        _import_torch()
        try:
            from omnivoice import VoiceClonePrompt
        except ImportError:
            from omnivoice.models.omnivoice import VoiceClonePrompt

        try:
            sig = inspect.signature(VoiceClonePrompt.load)
            if "map_location" in sig.parameters:
                return VoiceClonePrompt.load(str(path), map_location="cpu")
            return VoiceClonePrompt.load(str(path))
        except Exception as exc:
            raise VoiceValidationError(f"Failed to load OmniVoice profile '{path}': {exc}") from exc

    def _resolve_profile_instruct(self, profile: VoiceProfile) -> str | None:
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

    def _encode_clone_prompt(
        self,
        *,
        audio_mono_24k: NDArray[np.float32],
        ref_text: str | None,
    ) -> Any:
        padded = np.concatenate(
            [
                np.ascontiguousarray(audio_mono_24k, dtype=np.float32),
                np.zeros(TRAILING_SILENCE_SAMPLES, dtype=np.float32),
            ]
        )
        model = self._ensure_model()
        with self._inference_mode_ctx():
            prompt = model.create_voice_clone_prompt(
                (padded, REF_AUDIO_SAMPLE_RATE),
                ref_text=ref_text,
                preprocess_prompt=True,
            )
        self._cuda_empty_cache()
        return prompt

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
        """Validate profile and prepare/lock a speaker voice handle."""
        if not isinstance(speaker, str) or not speaker.strip():
            raise VoiceValidationError("speaker must be a non-empty string.")
        if not isinstance(profile, VoiceProfile):
            raise VoiceValidationError(
                f"Expected VoiceProfile instance, got {type(profile).__name__}."
            )

        # Pre-load mode, closed-vocabulary, and preset validation before touching weights.
        self.validate_profile(profile)
        canonical_instruct = self._resolve_profile_instruct(profile)

        if profile.mode == "profile":
            assert profile.profile_path is not None
            prompt = self._load_prompt_file(profile.profile_path)
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"profile:{profile.profile_path.name}",
                mode="profile",
                payload=prompt,
            )

        if profile.mode == "clone":
            assert profile.ref_audio is not None
            if not profile.ref_audio.is_file():
                raise VoiceValidationError(
                    f"Reference audio file not found for speaker '{speaker}': {profile.ref_audio}"
                )
            if cached_prompt_path is not None and cached_prompt_path.is_file():
                prompt = self._load_prompt_file(cached_prompt_path)
                return VoiceHandle(
                    speaker=speaker,
                    provider_name=self.name,
                    prompt_key=f"clone:{profile.ref_audio.name}",
                    mode="clone",
                    payload=prompt,
                    anchor_text=profile.ref_text,
                )

            try:
                ref_buf = load_audio(profile.ref_audio, target_sr=REF_AUDIO_SAMPLE_RATE, mono=True)
            except AudioProcessingError as exc:
                raise VoiceValidationError(
                    f"Failed to decode reference audio '{profile.ref_audio}' for speaker "
                    f"'{speaker}': {exc}"
                ) from exc

            if ref_buf.num_frames == 0 or ref_buf.peak_linear < SILENT_PEAK_THRESHOLD:
                raise VoiceValidationError(
                    f"Reference audio '{profile.ref_audio}' for speaker '{speaker}' is silent or empty."
                )

            dur_s = ref_buf.duration_s
            if profile.ref_text is not None and dur_s > MAX_REF_AUDIO_WITH_TEXT_DURATION_S:
                raise VoiceValidationError(
                    f"Reference audio '{profile.ref_audio}' is {dur_s:.1f}s (>30.0s) with "
                    "ref_text; trim reference audio to 3-10s."
                )
            if dur_s > MAX_REF_AUDIO_WARN_DURATION_S:
                logger.warning(
                    "Reference audio '%s' for speaker '%s' is %.1fs (>20s); "
                    "3-10s clean speech is recommended for OmniVoice cloning.",
                    profile.ref_audio,
                    speaker,
                    dur_s,
                )

            prompt = self._encode_clone_prompt(
                audio_mono_24k=ref_buf.samples[:, 0],
                ref_text=profile.ref_text,
            )
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"clone:{profile.ref_audio.name}",
                mode="clone",
                payload=prompt,
                anchor_text=profile.ref_text,
            )

        # mode in ("design", "auto")
        if not profile.lock_voice:
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="unlocked",
                mode=profile.mode,
                payload=None,
            )

        if cached_prompt_path is not None and cached_prompt_path.is_file():
            prompt = self._load_prompt_file(cached_prompt_path)
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"cached:{cached_prompt_path.name}",
                mode=profile.mode,
                payload=prompt,
                anchor_text=anchor_text,
            )

        if cached_anchor_audio is not None:
            raw_arr, raw_sr = cached_anchor_audio
            anchor_buf = AudioBuffer(samples=raw_arr, sample_rate=raw_sr).to_mono()
            if anchor_buf.sample_rate != REF_AUDIO_SAMPLE_RATE:
                anchor_buf = anchor_buf.resample(REF_AUDIO_SAMPLE_RATE)
            if anchor_buf.num_frames == 0 or anchor_buf.peak_linear < SILENT_PEAK_THRESHOLD:
                raise VoiceValidationError(
                    f"Cached anchor audio for speaker '{speaker}' is silent or empty."
                )
            if anchor_buf.duration_s < MIN_ANCHOR_DURATION_S:
                raise VoiceValidationError(
                    f"Cached anchor audio for speaker '{speaker}' is too short "
                    f"({anchor_buf.duration_s:.2f}s < {MIN_ANCHOR_DURATION_S:.1f}s)."
                )
            if anchor_buf.duration_s > MAX_ANCHOR_WARN_DURATION_S:
                logger.warning(
                    "Anchor audio for speaker '%s' is %.1fs (>%.1fs).",
                    speaker,
                    anchor_buf.duration_s,
                    MAX_ANCHOR_WARN_DURATION_S,
                )
            prompt = self._encode_clone_prompt(
                audio_mono_24k=anchor_buf.samples[:, 0],
                ref_text=anchor_text,
            )
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"anchor:{speaker}",
                mode=profile.mode,
                payload=prompt,
                anchor_text=anchor_text,
                anchor_audio=anchor_buf,
            )

        eff_lang = anchor_language if anchor_language is not None else profile.language
        if anchor_text is not None and anchor_text.strip():
            eff_anchor_text = anchor_text.strip()
        else:
            norm_lang = normalize_language_code(eff_lang) or "en"
            eff_anchor_text = CALIBRATION_PHRASES.get(norm_lang, CALIBRATION_PHRASES["en"])

        anchor_request = SynthesisRequest(
            text=eff_anchor_text,
            speaker=speaker,
            profile=profile,
            language=eff_lang,
            speed=1.0,
            seed=anchor_seed,
            denoise=profile.denoise,
            num_step=self._num_step,
            guidance_scale=self._guidance_scale,
            normalize_text=self._normalize_text,
        )
        anchor_synth = self.synthesize(anchor_request, voice_handle=None)
        anchor_buf = AudioBuffer.from_synthesized(anchor_synth).to_mono()
        if anchor_buf.sample_rate != REF_AUDIO_SAMPLE_RATE:
            anchor_buf = anchor_buf.resample(REF_AUDIO_SAMPLE_RATE)

        if anchor_buf.num_frames == 0 or anchor_buf.peak_linear < SILENT_PEAK_THRESHOLD:
            raise TTSSynthesisError(f"Synthesized anchor audio for speaker '{speaker}' is silent.")
        if anchor_buf.duration_s < MIN_ANCHOR_DURATION_S:
            raise TTSSynthesisError(
                f"Synthesized anchor audio for speaker '{speaker}' is too short "
                f"({anchor_buf.duration_s:.2f}s < {MIN_ANCHOR_DURATION_S:.1f}s)."
            )
        if anchor_buf.duration_s > MAX_ANCHOR_WARN_DURATION_S:
            logger.warning(
                "Synthesized anchor audio for speaker '%s' is %.1fs (>%.1fs).",
                speaker,
                anchor_buf.duration_s,
                MAX_ANCHOR_WARN_DURATION_S,
            )

        _ = canonical_instruct  # validated above
        prompt = self._encode_clone_prompt(
            audio_mono_24k=anchor_buf.samples[:, 0],
            ref_text=eff_anchor_text,
        )
        return VoiceHandle(
            speaker=speaker,
            provider_name=self.name,
            prompt_key=f"anchor:{speaker}",
            mode=profile.mode,
            payload=prompt,
            anchor_text=eff_anchor_text,
            anchor_audio=anchor_buf,
        )

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        """Synthesize a single turn with chunking, seed hygiene, and CUDA OOM recovery."""
        if not isinstance(request, SynthesisRequest):
            raise ConfigurationError(
                f"Expected SynthesisRequest instance, got {type(request).__name__}."
            )

        if request.normalize_text:
            _check_tn_available(request.language)

        # Pre-load validation of mode, closed-vocabulary instruct / preset.
        self.validate_profile(request.profile)
        base_instruct = self._resolve_profile_instruct(request.profile)

        if has_short_nonverbal_tag(request.text):
            logger.warning(
                "Short utterance (<8 words / <16 CJK chars) for speaker '%s' contains a "
                "non-verbal tag and may trigger an OmniVoice low-frequency drone artifact.",
                request.speaker,
            )

        prompt = (
            voice_handle.payload
            if voice_handle is not None and voice_handle.payload is not None
            else None
        )
        if has_leading_cmu_bracket(request.text) and prompt is None:
            logger.warning(
                "Leading CMU phoneme bracket for speaker '%s' without voice locking "
                "may drop its first phoneme (k2-fsa/OmniVoice#310).",
                request.speaker,
            )

        if request.profile.mode in ("auto", "profile"):
            effective_instruct: str | None = None
        else:
            effective_instruct = adapt_instruct_for_language(base_instruct, request.language)

        speed = float(request.speed)
        model = self._ensure_model()

        def _synthesize_with_bounds(max_words: int, max_cjk_chars: int) -> NDArray[np.float32]:
            chunks = chunk_long_text(request.text, max_words=max_words, max_cjk_chars=max_cjk_chars)
            if not chunks:
                raise TTSSynthesisError("Cannot synthesize empty text.")

            chunk_arrays: list[NDArray[np.float32]] = []
            for chunk_idx, chunk in enumerate(chunks):
                if request.seed is not None:
                    self._apply_seed((request.seed + chunk_idx) & 0x7FFFFFFF)

                gen_kwargs: dict[str, Any] = {
                    "text": chunk,
                    "speed": speed,
                    "pad_duration": 0.0,
                    "fade_duration": CHUNK_FADE_S,
                    "denoise": request.denoise,
                    "num_step": int(request.num_step),
                    "guidance_scale": float(request.guidance_scale),
                    "normalize_text": bool(request.normalize_text),
                }
                if request.language is not None:
                    gen_kwargs["language"] = request.language
                if prompt is not None:
                    gen_kwargs["voice_clone_prompt"] = prompt
                if effective_instruct is not None:
                    gen_kwargs["instruct"] = effective_instruct

                with self._inference_mode_ctx():
                    raw_out = model.generate(**gen_kwargs)
                self._cuda_empty_cache()
                chunk_arrays.append(_coerce_waveform_1d(raw_out))

            if len(chunk_arrays) == 1:
                return chunk_arrays[0]

            sr = self.sample_rate
            pause_buf = AudioBuffer.silence(CHUNK_PAUSE_S, sr, channels=1)
            stitched_parts: list[AudioBuffer] = []
            for idx, arr in enumerate(chunk_arrays):
                if idx > 0:
                    stitched_parts.append(pause_buf)
                buf = AudioBuffer(samples=arr, sample_rate=sr)
                buf = buf.fade_in(CHUNK_FADE_S).fade_out(CHUNK_FADE_S)
                stitched_parts.append(buf)
            combined = AudioBuffer.concat(stitched_parts)
            return np.ascontiguousarray(combined.samples[:, 0], dtype=np.float32)

        oom_message: str | None = None
        try:
            waveform = _synthesize_with_bounds(35, 65)
        except Exception as exc:
            if not _is_cuda_oom_error(exc):
                if isinstance(
                    exc,
                    (
                        TTSSynthesisError,
                        VoiceValidationError,
                        MissingDependencyError,
                        ConfigurationError,
                    ),
                ):
                    raise
                raise TTSSynthesisError(
                    f"OmniVoice synthesis failed for speaker '{request.speaker}': {exc}"
                ) from exc
            oom_message = str(exc)

        # OOM recovery runs strictly outside the except block so traceback frames release GPU tensors.
        if oom_message is not None:
            logger.warning(
                "CUDA OutOfMemoryError for speaker '%s' (%s); clearing cache and retrying "
                "once with smaller chunks.",
                request.speaker,
                oom_message,
            )
            gc.collect()
            self._cuda_empty_cache()
            try:
                waveform = _synthesize_with_bounds(20, 36)
            except Exception as retry_exc:
                raise TTSSynthesisError(
                    f"OmniVoice synthesis failed after CUDA OOM retry for speaker "
                    f"'{request.speaker}': {retry_exc}"
                ) from retry_exc

        return SynthesizedAudio(samples=waveform, sample_rate=self.sample_rate)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        """Atomically persist a locked ``VoiceHandle`` prompt payload to disk."""
        if not isinstance(handle, VoiceHandle):
            raise VoiceValidationError(
                f"Expected VoiceHandle instance, got {type(handle).__name__}."
            )
        if handle.payload is None:
            raise VoiceValidationError(
                f"Cannot save unlocked VoiceHandle for speaker '{handle.speaker}' without a payload."
            )

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{out_path.name}"

        try:
            if hasattr(handle.payload, "save"):
                handle.payload.save(str(tmp_path))
            elif importlib.util.find_spec("torch") is not None:
                torch_mod = _import_torch()
                torch_mod.save(handle.payload, tmp_path)
            else:
                raise VoiceValidationError(
                    "Cannot persist OmniVoice handle: payload has no .save() method and torch is unavailable."
                )
            os.replace(tmp_path, out_path)
        except Exception as exc:
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()
            if isinstance(exc, VoiceValidationError):
                raise
            raise VoiceValidationError(f"Failed to save voice profile '{out_path}': {exc}") from exc

    def list_presets(self) -> dict[str, VoicePreset]:
        """Return all 17 verified closed-vocabulary built-in voice presets."""
        return dict(VOICE_PRESETS)

    def close(self) -> None:
        """Release the loaded OmniVoice model and reclaim CUDA cache."""
        self._model = None
        gc.collect()
        self._cuda_empty_cache()


__all__ = [
    "FAKE_PROFILE_SNIFF_BYTES",
    "MAX_ANCHOR_WARN_DURATION_S",
    "MAX_REF_AUDIO_WARN_DURATION_S",
    "MAX_REF_AUDIO_WITH_TEXT_DURATION_S",
    "MIN_ANCHOR_DURATION_S",
    "REF_AUDIO_SAMPLE_RATE",
    "TRAILING_SILENCE_SAMPLES",
    "OmniVoiceModelProtocol",
    "OmniVoiceProvider",
    "resolve_device_and_dtype",
]
