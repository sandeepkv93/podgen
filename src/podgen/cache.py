"""Two-level content-addressed atomic cache (.podgen_cache/turns + prompts)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import soundfile as sf

from podgen.audio.buffer import AudioBuffer
from podgen.audio.io import load_audio
from podgen.exceptions import AudioProcessingError, CacheError, MissingDependencyError
from podgen.models import VoiceHandle, VoiceMode
from podgen.tts.base import TTSProvider

logger = logging.getLogger("podgen.cache")

CACHE_SCHEMA_VERSION = 1
_HASH_CHUNK_BYTES = 65536


def _safe_unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        if path.exists():
            path.unlink()


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{path.name}"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(dict(payload), fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        _safe_unlink(tmp_path)
        raise CacheError(f"Failed to write cache metadata '{path}': {exc}") from exc


def sha256_file_bytes(path: Path) -> str:
    """Compute SHA-256 hex digest of ``path`` using 64 KiB chunked reads."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
    except OSError as exc:
        raise CacheError(f"Failed to read file for SHA-256 hashing '{file_path}': {exc}") from exc
    return hasher.hexdigest()


def _hash_tuple(items: tuple[Any, ...]) -> str:
    encoded = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_prompt_key(
    *,
    provider_name: str,
    model_id: str,
    mode: VoiceMode,
    lock_voice: bool = True,
    canonical_instruct: str | None = None,
    anchor_text: str | None = None,
    anchor_language: str | None = None,
    anchor_seed: int | None = None,
    num_step: int = 32,
    guidance_scale: float = 2.0,
    normalize_text: bool = False,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    asr_model_id: str | None = None,
    profile_path: Path | None = None,
) -> str:
    """Compute the deterministic content-addressed key for a speaker's voice prompt."""
    if mode in ("design", "auto") and not lock_voice:
        return "unlocked"

    if mode == "clone":
        if ref_audio is None:
            raise CacheError("compute_prompt_key(mode='clone') requires 'ref_audio'.")
        ref_hash = sha256_file_bytes(ref_audio)
        effective_asr = (asr_model_id or "") if not ref_text else ""
        return _hash_tuple(
            (
                CACHE_SCHEMA_VERSION,
                provider_name,
                model_id,
                "clone",
                ref_hash,
                ref_text or "",
                effective_asr,
            )
        )

    if mode == "profile":
        if profile_path is None:
            raise CacheError("compute_prompt_key(mode='profile') requires 'profile_path'.")
        profile_hash = sha256_file_bytes(profile_path)
        return _hash_tuple(
            (
                CACHE_SCHEMA_VERSION,
                provider_name,
                model_id,
                "profile",
                profile_hash,
            )
        )

    return _hash_tuple(
        (
            CACHE_SCHEMA_VERSION,
            provider_name,
            model_id,
            mode,
            canonical_instruct or "",
            anchor_text or "",
            anchor_language or "",
            anchor_seed,
            int(num_step),
            float(guidance_scale),
            bool(normalize_text),
        )
    )


def compute_turn_key(
    *,
    provider_name: str,
    model_id: str,
    prompt_key: str,
    turn_text: str,
    effective_instruct: str | None = None,
    effective_language: str | None = None,
    effective_speed: float = 1.0,
    turn_seed: int | None = None,
    denoise: bool = True,
    num_step: int = 32,
    guidance_scale: float = 2.0,
    normalize_text: bool = False,
) -> str:
    """Compute the deterministic content-addressed key for a synthesized dialogue turn."""
    return _hash_tuple(
        (
            CACHE_SCHEMA_VERSION,
            provider_name,
            model_id,
            prompt_key,
            turn_text,
            effective_instruct or "",
            effective_language or "",
            f"{float(effective_speed):.4f}",
            turn_seed,
            bool(denoise),
            int(num_step),
            float(guidance_scale),
            bool(normalize_text),
        )
    )


class PodgenCache:
    """Two-level atomic disk cache storing synthesized turn WAVs and locked voice prompts."""

    def __init__(self, cache_dir: Path | str = Path(".podgen_cache")) -> None:
        self.cache_dir = Path(cache_dir)

    @property
    def turns_dir(self) -> Path:
        return self.cache_dir / "turns"

    @property
    def prompts_dir(self) -> Path:
        return self.cache_dir / "prompts"

    def turn_paths(self, turn_key: str) -> tuple[Path, Path]:
        return self.turns_dir / f"{turn_key}.wav", self.turns_dir / f"{turn_key}.json"

    def prompt_paths(self, prompt_key: str) -> tuple[Path, Path]:
        return self.prompts_dir / f"{prompt_key}.pt", self.prompts_dir / f"{prompt_key}.json"

    def get_turn(self, turn_key: str) -> AudioBuffer | None:
        """Load a cached turn WAV if both WAV and metadata are intact; purge on corruption."""
        wav_path, meta_path = self.turn_paths(turn_key)
        wav_exists = wav_path.exists()
        meta_exists = meta_path.exists()
        if not wav_exists and not meta_exists:
            return None

        try:
            if not wav_path.is_file() or not meta_path.is_file():
                raise CacheError("Incomplete turn cache pair.")

            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw_meta, dict):
                raise CacheError("Turn metadata must be a JSON object.")
            if raw_meta.get("schema_version") != CACHE_SCHEMA_VERSION:
                raise CacheError("Incompatible turn cache schema version.")

            buf = load_audio(wav_path)
            if buf.num_frames <= 0:
                raise CacheError("Cached turn WAV has zero frames.")
            return buf
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            KeyError,
            ValueError,
            TypeError,
            AudioProcessingError,
            MissingDependencyError,
            CacheError,
        ):
            logger.warning("Corrupt cache entry %s; regenerating", turn_key)
            _safe_unlink(wav_path)
            _safe_unlink(meta_path)
            return None

    def save_turn(
        self,
        turn_key: str,
        buffer: AudioBuffer,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically persist a turn's ``AudioBuffer`` WAV and JSON sidecar."""
        if not isinstance(buffer, AudioBuffer):
            raise CacheError(f"save_turn expects an AudioBuffer, got {type(buffer).__name__}.")
        if buffer.num_frames <= 0:
            raise CacheError("Cannot cache an empty AudioBuffer.")

        self.turns_dir.mkdir(parents=True, exist_ok=True)
        wav_path, meta_path = self.turn_paths(turn_key)
        tmp_wav = self.turns_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{wav_path.name}"

        try:
            with sf.SoundFile(
                str(tmp_wav),
                mode="w",
                samplerate=buffer.sample_rate,
                channels=buffer.num_channels,
                format="WAV",
                subtype="FLOAT",
            ) as sf_out:
                sf_out.write(buffer.samples)
                sf_out.flush()
            _fsync_file(tmp_wav)
            os.replace(tmp_wav, wav_path)
        except (sf.LibsndfileError, RuntimeError, OSError) as exc:
            _safe_unlink(tmp_wav)
            _safe_unlink(wav_path)
            raise CacheError(f"Failed to write cached turn WAV '{wav_path}': {exc}") from exc

        meta_payload: dict[str, Any] = dict(metadata) if metadata is not None else {}
        meta_payload.update(
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "turn_key": turn_key,
                "sample_rate": buffer.sample_rate,
                "channels": buffer.num_channels,
                "num_frames": buffer.num_frames,
            }
        )
        try:
            _atomic_write_json(meta_path, meta_payload)
        except CacheError:
            _safe_unlink(wav_path)
            raise
        return wav_path

    def get_prompt_path(self, prompt_key: str) -> Path | None:
        """Return validated cached prompt ``.pt`` path, or purge and return ``None`` on corruption."""
        if not prompt_key or prompt_key == "unlocked":
            return None

        pt_path, meta_path = self.prompt_paths(prompt_key)
        pt_exists = pt_path.exists()
        meta_exists = meta_path.exists()
        if not pt_exists and not meta_exists:
            return None

        try:
            if not pt_path.is_file() or not meta_path.is_file():
                raise CacheError("Incomplete prompt cache pair.")

            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw_meta, dict):
                raise CacheError("Prompt metadata must be a JSON object.")
            if raw_meta.get("schema_version") != CACHE_SCHEMA_VERSION:
                raise CacheError("Incompatible prompt cache schema version.")

            if pt_path.stat().st_size <= 0:
                raise CacheError("Cached prompt file is empty.")

            with pt_path.open("rb") as fh:
                head = fh.read(128)
            starts_json = head.lstrip().startswith(b"{")
            is_fake = raw_meta.get("provider") == "fake"
            if is_fake:
                pt_data = json.loads(pt_path.read_text(encoding="utf-8"))
                if not isinstance(pt_data, dict) or pt_data.get("podgen_fake_voice_profile") != 1:
                    raise CacheError("Corrupt fake voice prompt JSON.")
            elif starts_json:
                try:
                    pt_data = json.loads(pt_path.read_text(encoding="utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise CacheError("Corrupt JSON voice prompt.") from exc
                if isinstance(pt_data, dict) and "podgen_fake_voice_profile" in pt_data:
                    raise CacheError("Fake voice profile JSON cached under non-fake provider.")

            return pt_path
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            KeyError,
            ValueError,
            TypeError,
            CacheError,
        ):
            logger.warning("Corrupt cache entry %s; regenerating", prompt_key)
            _safe_unlink(pt_path)
            _safe_unlink(meta_path)
            return None

    def save_prompt(
        self,
        prompt_key: str,
        handle: VoiceHandle,
        provider: TTSProvider,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically persist a locked voice prompt ``.pt`` and its JSON sidecar."""
        if not prompt_key or prompt_key == "unlocked":
            raise CacheError("Cannot cache an unlocked voice prompt.")
        if handle.payload is None:
            raise CacheError(
                f"Cannot cache VoiceHandle for speaker '{handle.speaker}' without a payload."
            )

        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        pt_path, meta_path = self.prompt_paths(prompt_key)
        tmp_pt = self.prompts_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{pt_path.name}"

        try:
            provider.save_voice_handle(handle, tmp_pt)
            if not tmp_pt.is_file() or tmp_pt.stat().st_size <= 0:
                raise CacheError(f"Provider did not write non-empty prompt to '{tmp_pt}'.")
            _fsync_file(tmp_pt)
            os.replace(tmp_pt, pt_path)
        except Exception as exc:
            _safe_unlink(tmp_pt)
            _safe_unlink(pt_path)
            if isinstance(exc, CacheError):
                raise
            raise CacheError(f"Failed to save cached prompt '{pt_path}': {exc}") from exc

        meta_payload: dict[str, Any] = dict(metadata) if metadata is not None else {}
        meta_payload.update(
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "prompt_key": prompt_key,
                "provider": provider.name,
                "speaker": handle.speaker,
                "mode": handle.mode,
            }
        )
        try:
            _atomic_write_json(meta_path, meta_payload)
        except CacheError:
            _safe_unlink(pt_path)
            raise
        return pt_path


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "PodgenCache",
    "compute_prompt_key",
    "compute_turn_key",
    "sha256_file_bytes",
]
