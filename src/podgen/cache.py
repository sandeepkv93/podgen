"""Two-level content-addressed atomic cache (.podgen_cache/turns + prompts)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import soundfile as sf

from podgen.audio.buffer import AudioBuffer
from podgen.audio.io import load_audio
from podgen.exceptions import AudioProcessingError, CacheError, MissingDependencyError
from podgen.models import VoiceHandle, VoiceMode
from podgen.tts.base import TTSProvider, get_provider_capabilities

logger = logging.getLogger("podgen.cache")

CACHE_SCHEMA_VERSION = 1
_HASH_CHUNK_BYTES = 65536
_TMP_PREFIX = ".tmp_"
_STALE_TMP_SECONDS = 3600.0
_SECONDS_PER_DAY = 86400.0


def _normalize_prompt_ext(ext: str) -> str:
    cleaned = ext.strip()
    if not cleaned:
        return ".pt"
    return cleaned if cleaned.startswith(".") else f".{cleaned}"


def _safe_unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        if path.exists():
            path.unlink()


def _touch(*paths: Path) -> None:
    """Mark cache files as used now (mtime == last use); never fail a cache hit."""
    for path in paths:
        with contextlib.suppress(OSError):
            os.utime(path, None)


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


def _finalize_hash_tuple(
    base_items: tuple[Any, ...],
    *,
    provider_options: tuple[tuple[str, str], ...] = (),
    provider_fingerprint: str = "",
) -> str:
    extra: list[Any] = []
    if provider_options:
        extra.append([list(pair) for pair in provider_options])
    if provider_fingerprint:
        extra.append(provider_fingerprint)
    if not extra:
        return _hash_tuple(base_items)
    return _hash_tuple((*base_items, *extra))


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
    voice_id: str | None = None,
    provider_options: tuple[tuple[str, str], ...] = (),
    provider_fingerprint: str = "",
) -> str:
    """Compute the deterministic content-addressed key for a speaker's voice prompt."""
    if mode in ("design", "auto") and not lock_voice:
        return "unlocked"

    if mode == "voice":
        return _finalize_hash_tuple(
            (
                CACHE_SCHEMA_VERSION,
                provider_name,
                model_id,
                "voice",
                voice_id or "",
            ),
            provider_options=provider_options,
            provider_fingerprint=provider_fingerprint,
        )

    if mode == "clone":
        if ref_audio is None:
            raise CacheError("compute_prompt_key(mode='clone') requires 'ref_audio'.")
        ref_hash = sha256_file_bytes(ref_audio)
        effective_asr = (asr_model_id or "") if not ref_text else ""
        return _finalize_hash_tuple(
            (
                CACHE_SCHEMA_VERSION,
                provider_name,
                model_id,
                "clone",
                ref_hash,
                ref_text or "",
                effective_asr,
            ),
            provider_options=provider_options,
            provider_fingerprint=provider_fingerprint,
        )

    if mode == "profile":
        if profile_path is None:
            raise CacheError("compute_prompt_key(mode='profile') requires 'profile_path'.")
        profile_hash = sha256_file_bytes(profile_path)
        return _finalize_hash_tuple(
            (
                CACHE_SCHEMA_VERSION,
                provider_name,
                model_id,
                "profile",
                profile_hash,
            ),
            provider_options=provider_options,
            provider_fingerprint=provider_fingerprint,
        )

    return _finalize_hash_tuple(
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
        ),
        provider_options=provider_options,
        provider_fingerprint=provider_fingerprint,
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
    provider_fingerprint: str = "",
) -> str:
    """Compute the deterministic content-addressed key for a synthesized dialogue turn."""
    return _finalize_hash_tuple(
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
        ),
        provider_fingerprint=provider_fingerprint,
    )


@dataclass(frozen=True)
class _ScannedFile:
    path: Path
    size: int
    mtime: float


@dataclass(frozen=True)
class _DirScan:
    files: list[_ScannedFile]  # regular, non-temp files (what stats() looks at)
    tmp_files: list[_ScannedFile]  # regular ``.tmp_*`` files


@dataclass(frozen=True)
class _Group:
    key: str
    data: list[_ScannedFile]
    sidecar: list[_ScannedFile]


@dataclass(frozen=True)
class _Candidate:
    recency: float
    key: str
    kind: Literal["turns", "prompts"]
    files: tuple[_ScannedFile, ...]


def _scan_dir(directory: Path) -> _DirScan:
    files: list[_ScannedFile] = []
    tmp_files: list[_ScannedFile] = []
    if not directory.is_dir():
        return _DirScan(files, tmp_files)
    try:
        entries = sorted(directory.iterdir(), key=lambda e: e.name)
    except OSError as exc:
        logger.warning("Failed to list cache directory '%s': %s", directory, exc)
        return _DirScan(files, tmp_files)
    for entry in entries:
        try:
            if not entry.is_file():
                continue
            st = entry.stat()
        except OSError:
            continue
        scanned = _ScannedFile(entry, st.st_size, st.st_mtime)
        (tmp_files if entry.name.startswith(_TMP_PREFIX) else files).append(scanned)
    return _DirScan(files, tmp_files)


def _build_groups(
    data: dict[str, list[_ScannedFile]], sidecar: dict[str, list[_ScannedFile]]
) -> list[_Group]:
    return [
        _Group(key, data.get(key, []), sidecar.get(key, []))
        for key in sorted(data.keys() | sidecar.keys())
    ]


def _group_turn_files(files: list[_ScannedFile]) -> list[_Group]:
    """Pair ``<key>.wav`` with ``<key>.json``; other files are not cache entries."""
    data: dict[str, list[_ScannedFile]] = {}
    sidecar: dict[str, list[_ScannedFile]] = {}
    for f in files:
        suffix = f.path.suffix
        if suffix == ".wav":
            data.setdefault(f.path.stem, []).append(f)
        elif suffix == ".json":
            sidecar.setdefault(f.path.stem, []).append(f)
    return _build_groups(data, sidecar)


def _group_prompt_files(files: list[_ScannedFile]) -> list[_Group]:
    """Pair prompt data files with their sidecars using the same rule as ``stats()``.

    ``<key>.meta.json`` is always a sidecar; ``<key>.json`` is a sidecar unless a
    ``<key>.meta.json`` exists, in which case it is the data file of a ``.json`` prompt.
    Any other ``<key>.<ext>`` is a data file. Files without an extension are ignored.
    """
    names = {f.path.name for f in files}
    data: dict[str, list[_ScannedFile]] = {}
    sidecar: dict[str, list[_ScannedFile]] = {}
    for f in files:
        name = f.path.name
        if name.endswith(".meta.json"):
            key = name[: -len(".meta.json")]
            if key:
                sidecar.setdefault(key, []).append(f)
        elif f.path.suffix == ".json":
            key = f.path.stem
            if f"{key}.meta.json" in names:
                data.setdefault(key, []).append(f)
            else:
                sidecar.setdefault(key, []).append(f)
        elif f.path.suffix:
            data.setdefault(f.path.stem, []).append(f)
    return _build_groups(data, sidecar)


def _count_prompt_entries(names: set[str]) -> int:
    """Count prompt entries exactly like ``PodgenCache.stats()`` does."""
    count = 0
    for name in names:
        path = Path(name)
        is_sidecar = name.endswith(".meta.json") or (
            path.suffix == ".json" and f"{path.stem}.meta.json" not in names
        )
        if not is_sidecar:
            count += 1
    return count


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

    def prompt_paths(self, prompt_key: str, *, ext: str = ".pt") -> tuple[Path, Path]:
        norm_ext = _normalize_prompt_ext(ext)
        meta_suffix = ".meta.json" if norm_ext == ".json" else ".json"
        return (
            self.prompts_dir / f"{prompt_key}{norm_ext}",
            self.prompts_dir / f"{prompt_key}{meta_suffix}",
        )

    def get_turn(self, turn_key: str) -> AudioBuffer | None:
        """Load a cached turn WAV if both WAV and metadata are intact; purge on corruption.

        A validated hit refreshes the mtime of both pair files (mtime == last use) so that
        :meth:`prune` evicts by last use. Entries saved before touch-on-hit existed carry
        save-time mtimes until their next hit.
        """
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
            _touch(wav_path, meta_path)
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

    def get_prompt_path(self, prompt_key: str, *, ext: str = ".pt") -> Path | None:
        """Return validated cached prompt path, or purge and return ``None`` on corruption.

        A validated hit refreshes the mtime of both pair files (mtime == last use); see
        :meth:`get_turn`.
        """
        if not prompt_key or prompt_key == "unlocked":
            return None

        pt_path, meta_path = self.prompt_paths(prompt_key, ext=ext)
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

            _touch(pt_path, meta_path)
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
        *,
        ext: str | None = None,
    ) -> Path:
        """Atomically persist a locked voice prompt file and its JSON sidecar."""
        if not prompt_key or prompt_key == "unlocked":
            raise CacheError("Cannot cache an unlocked voice prompt.")
        if handle.payload is None:
            raise CacheError(
                f"Cannot cache VoiceHandle for speaker '{handle.speaker}' without a payload."
            )

        resolved_ext = (
            ext if ext is not None else get_provider_capabilities(provider).prompt_extension
        )
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        pt_path, meta_path = self.prompt_paths(prompt_key, ext=resolved_ext)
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

    def stats(self) -> CacheStats:
        """Return entry counts and total disk usage for this cache directory."""
        turn_entries = 0
        prompt_entries = 0
        total_bytes = 0

        if self.turns_dir.is_dir():
            for entry in self.turns_dir.iterdir():
                if entry.name.startswith(".tmp_") or not entry.is_file():
                    continue
                if entry.suffix == ".wav":
                    turn_entries += 1
                with contextlib.suppress(OSError):
                    total_bytes += entry.stat().st_size

        if self.prompts_dir.is_dir():
            prompt_files = [
                e
                for e in self.prompts_dir.iterdir()
                if not e.name.startswith(".tmp_") and e.is_file()
            ]
            prompt_names = {e.name for e in prompt_files}
            for entry in prompt_files:
                is_sidecar = entry.name.endswith(".meta.json") or (
                    entry.suffix == ".json" and f"{entry.stem}.meta.json" not in prompt_names
                )
                if not is_sidecar:
                    prompt_entries += 1
                with contextlib.suppress(OSError):
                    total_bytes += entry.stat().st_size

        return CacheStats(
            cache_dir=self.cache_dir,
            turn_entries=turn_entries,
            prompt_entries=prompt_entries,
            total_bytes=total_bytes,
        )

    def clear(self, *, turns: bool = True, prompts: bool = True) -> int:
        """Delete cached turn and/or prompt files and return the number of files removed."""
        removed = 0
        target_dirs: list[Path] = []
        if turns:
            target_dirs.append(self.turns_dir)
        if prompts:
            target_dirs.append(self.prompts_dir)

        for directory in target_dirs:
            if not directory.is_dir():
                continue
            for entry in list(directory.iterdir()):
                if entry.is_file():
                    try:
                        entry.unlink()
                        removed += 1
                    except OSError as exc:
                        logger.warning("Failed to remove cache file '%s': %s", entry, exc)
        return removed

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        max_bytes: int | None = None,
        turns: bool = True,
        prompts: bool = True,
        dry_run: bool = False,
        now: float | None = None,
    ) -> CachePruneResult:
        """Remove stale cache entries by age and/or evict least-recently-used entries by size.

        At least one of ``max_age_days`` / ``max_bytes`` is required. Recency is the newest
        file mtime in an entry's pair (kept fresh by touch-on-hit, so it means *last use*;
        entries saved before touch-on-hit carry save-time mtimes until their next hit).
        An entry's size is the sum of both pair files.

        Within the selected kinds (``turns`` / ``prompts``), in order:

        1. Stale ``.tmp_*`` files (mtime older than one hour) are removed; fresher temp files
           may belong to an active writer and are never touched. Temp files never count toward
           entry counts or the size budget.
        2. Orphans (a data file without its sidecar or vice versa) are removed regardless of
           the budgets. Files that are neither data nor sidecar shaped are left alone.
        3. Entries with recency older than ``now - max_age_days * 86400`` are removed.
        4. If the entries still present in the *selected* kinds exceed ``max_bytes``, whole
           entries are evicted oldest-recency-first (ties broken by key) until the total is at
           or under the budget; eviction stops as soon as the budget is met.

        The size budget applies to the selected kinds only: with ``turns=True, prompts=False``
        prompt bytes neither count toward the budget nor get evicted (``remaining_bytes`` in
        the result still reports the whole cache, like :meth:`stats`). Unrecognized files do
        not count toward the budget.

        ``dry_run=True`` computes the identical result without deleting anything. A failed
        unlink is logged and never raised: only files actually removed are counted, and an
        entry counts as removed only if both of its files are gone. ``removed_bytes`` includes
        orphan and stale temp files. ``now`` (epoch seconds) defaults to :func:`time.time`.
        A missing cache directory prunes to an all-zero result and is not created.
        """
        if max_age_days is None and max_bytes is None:
            raise CacheError("prune requires at least one of 'max_age_days' or 'max_bytes'.")
        if max_age_days is not None and (
            isinstance(max_age_days, bool)
            or not isinstance(max_age_days, (int, float))
            or not math.isfinite(max_age_days)
            or max_age_days <= 0
        ):
            raise CacheError("'max_age_days' must be a finite number greater than 0.")
        if max_bytes is not None and (
            isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0
        ):
            raise CacheError("'max_bytes' must be an integer >= 0.")
        if not turns and not prompts:
            raise CacheError("prune requires at least one of 'turns' or 'prompts' to be selected.")

        now_s = time.time() if now is None else float(now)
        tmp_cutoff = now_s - _STALE_TMP_SECONDS
        age_cutoff = None if max_age_days is None else now_s - max_age_days * _SECONDS_PER_DAY

        turn_scan = _scan_dir(self.turns_dir)
        prompt_scan = _scan_dir(self.prompts_dir)
        all_files = [*turn_scan.files, *prompt_scan.files]

        gone: set[Path] = set()
        removed_bytes = 0

        def remove(files: Iterable[_ScannedFile]) -> int:
            """Delete ``files``; return how many are now gone (removed or already missing)."""
            nonlocal removed_bytes
            count = 0
            for f in files:
                if not dry_run:
                    try:
                        f.path.unlink()
                    except FileNotFoundError:
                        gone.add(f.path)  # vanished concurrently: gone, but not removed by us
                        count += 1
                        continue
                    except OSError as exc:
                        logger.warning("Failed to remove cache file '%s': %s", f.path, exc)
                        continue
                gone.add(f.path)
                removed_bytes += f.size
                count += 1
            return count

        selected: list[tuple[Literal["turns", "prompts"], _DirScan, list[_Group]]] = []
        if turns:
            selected.append(("turns", turn_scan, _group_turn_files(turn_scan.files)))
        if prompts:
            selected.append(("prompts", prompt_scan, _group_prompt_files(prompt_scan.files)))

        removed_entries = {"turns": 0, "prompts": 0}
        removed_orphan_files = 0
        removed_tmp_files = 0
        entry_files: list[_ScannedFile] = []
        candidates: list[_Candidate] = []
        for kind, scan, groups in selected:
            for tmp_file in scan.tmp_files:
                if tmp_file.mtime < tmp_cutoff:
                    removed_tmp_files += remove([tmp_file])
            for group in groups:
                files = (*group.data, *group.sidecar)
                if not (group.data and group.sidecar):
                    removed_orphan_files += remove(files)
                    continue
                entry_files.extend(files)
                recency = max(f.mtime for f in files)
                if age_cutoff is not None and recency < age_cutoff:
                    if remove(files) == len(files):
                        removed_entries[kind] += 1
                    continue
                candidates.append(_Candidate(recency, group.key, kind, files))

        if max_bytes is not None:
            live_bytes = sum(f.size for f in entry_files if f.path not in gone)
            for cand in sorted(candidates, key=lambda c: (c.recency, c.key, c.kind)):
                if live_bytes <= max_bytes:
                    break
                n_gone = remove(cand.files)
                live_bytes -= sum(f.size for f in cand.files if f.path in gone)
                if n_gone == len(cand.files):
                    removed_entries[cand.kind] += 1

        remaining_turn_names = {f.path.name for f in turn_scan.files if f.path not in gone}
        remaining_prompt_names = {f.path.name for f in prompt_scan.files if f.path not in gone}
        return CachePruneResult(
            dry_run=dry_run,
            removed_turn_entries=removed_entries["turns"],
            removed_prompt_entries=removed_entries["prompts"],
            removed_orphan_files=removed_orphan_files,
            removed_tmp_files=removed_tmp_files,
            removed_bytes=removed_bytes,
            remaining_turn_entries=sum(1 for n in remaining_turn_names if n.endswith(".wav")),
            remaining_prompt_entries=_count_prompt_entries(remaining_prompt_names),
            remaining_bytes=sum(f.size for f in all_files if f.path not in gone),
        )


@dataclass(frozen=True)
class CacheStats:
    """Summary statistics for a :class:`PodgenCache` directory."""

    cache_dir: Path
    turn_entries: int
    prompt_entries: int
    total_bytes: int


@dataclass(frozen=True)
class CachePruneResult:
    """Outcome of :meth:`PodgenCache.prune` (identical numbers for dry runs).

    ``removed_bytes`` covers every file removed (entries, orphans and stale temp files);
    ``remaining_*`` mirror :meth:`PodgenCache.stats` over the whole cache.
    """

    dry_run: bool
    removed_turn_entries: int
    removed_prompt_entries: int
    removed_orphan_files: int
    removed_tmp_files: int
    removed_bytes: int
    remaining_turn_entries: int
    remaining_prompt_entries: int
    remaining_bytes: int


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "CachePruneResult",
    "CacheStats",
    "PodgenCache",
    "compute_prompt_key",
    "compute_turn_key",
    "sha256_file_bytes",
]
