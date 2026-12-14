"""Codec I/O: soundfile native WAV/FLAC/OGG and chunked <=1 MiB ffmpeg PCM-pipe + FFMETADATA1."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from podgen.audio.buffer import AudioBuffer, _require_int
from podgen.exceptions import AudioExportError, AudioProcessingError, MissingDependencyError
from podgen.models import ChapterMarker, EpisodeMetadata

logger = logging.getLogger("podgen.audio.io")

SUPPORTED_EXPORT_FORMATS: frozenset[str] = frozenset({"wav", "flac", "ogg", "mp3", "m4a", "opus"})
_OPUS_SUPPORTED_RATES: frozenset[int] = frozenset({8000, 12000, 16000, 24000, 48000})
_STREAM_CHUNK_BYTES: int = 1024 * 1024
_FFMPEG_TIMEOUT_S: float = 300.0

_ISO639_1_TO_2: dict[str, str] = {
    "ar": "ara",
    "bn": "ben",
    "bg": "bul",
    "ca": "cat",
    "cs": "ces",
    "cy": "cym",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "et": "est",
    "fa": "fas",
    "fi": "fin",
    "fr": "fra",
    "ga": "gle",
    "gu": "guj",
    "he": "heb",
    "hi": "hin",
    "hr": "hrv",
    "hu": "hun",
    "id": "ind",
    "is": "isl",
    "it": "ita",
    "ja": "jpn",
    "kn": "kan",
    "ko": "kor",
    "lt": "lit",
    "lv": "lav",
    "ml": "mal",
    "mr": "mar",
    "ms": "msa",
    "nb": "nob",
    "nl": "nld",
    "nn": "nno",
    "no": "nor",
    "pa": "pan",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sk": "slk",
    "sl": "slv",
    "sr": "srp",
    "sv": "swe",
    "sw": "swa",
    "ta": "tam",
    "te": "tel",
    "th": "tha",
    "tl": "tgl",
    "tr": "tur",
    "uk": "ukr",
    "ur": "urd",
    "vi": "vie",
    "zh": "zho",
}

_LANGUAGE_NAME_TO_ISO639_2: dict[str, str] = {
    "arabic": "ara",
    "bengali": "ben",
    "bulgarian": "bul",
    "catalan": "cat",
    "chinese": "zho",
    "croatian": "hrv",
    "czech": "ces",
    "danish": "dan",
    "dutch": "nld",
    "english": "eng",
    "estonian": "est",
    "finnish": "fin",
    "french": "fra",
    "german": "deu",
    "greek": "ell",
    "gujarati": "guj",
    "hebrew": "heb",
    "hindi": "hin",
    "hungarian": "hun",
    "icelandic": "isl",
    "indonesian": "ind",
    "irish": "gle",
    "italian": "ita",
    "japanese": "jpn",
    "kannada": "kan",
    "korean": "kor",
    "latvian": "lav",
    "lithuanian": "lit",
    "malay": "msa",
    "malayalam": "mal",
    "mandarin": "zho",
    "marathi": "mar",
    "norwegian": "nor",
    "persian": "fas",
    "polish": "pol",
    "portuguese": "por",
    "punjabi": "pan",
    "romanian": "ron",
    "russian": "rus",
    "serbian": "srp",
    "slovak": "slk",
    "slovenian": "slv",
    "spanish": "spa",
    "swahili": "swa",
    "swedish": "swe",
    "tagalog": "tgl",
    "tamil": "tam",
    "telugu": "tel",
    "thai": "tha",
    "turkish": "tur",
    "ukrainian": "ukr",
    "urdu": "urd",
    "vietnamese": "vie",
    "welsh": "cym",
}


def _iso639_2_language(lang: str) -> str | None:
    """Normalize a BCP-47/POSIX tag or language name to an ISO 639-2/T 3-letter code."""
    if not isinstance(lang, str):
        return None
    cleaned = lang.strip()
    if not cleaned:
        return None

    # Strip POSIX codeset/modifier suffixes (e.g. 'en_US.UTF-8', 'sr_RS@latin').
    base = cleaned.split(".", 1)[0].split("@", 1)[0].strip()
    if not base:
        return None

    lowered = base.lower()
    if lowered in _LANGUAGE_NAME_TO_ISO639_2:
        return _LANGUAGE_NAME_TO_ISO639_2[lowered]

    primary = lowered.replace("_", "-").split("-", 1)[0].strip()
    if primary in _ISO639_1_TO_2:
        return _ISO639_1_TO_2[primary]
    if primary in _LANGUAGE_NAME_TO_ISO639_2:
        return _LANGUAGE_NAME_TO_ISO639_2[primary]
    if len(primary) == 3 and primary.isascii() and primary.isalpha():
        return primary
    return None


def _missing_ffmpeg_message(action: str, *, suggest_native: bool = False) -> str:
    msg = (
        f"{action} requires ffmpeg on PATH. "
        "Install ffmpeg (Ubuntu/Debian: 'sudo apt install ffmpeg', "
        "macOS: 'brew install ffmpeg', Windows: 'winget install Gyan.FFmpeg')"
    )
    if suggest_native:
        msg += ", or export to a native format (.wav, .flac, .ogg)."
    else:
        msg += "."
    return msg


def _safe_unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        if path.exists():
            path.unlink()


def _validate_io_path(path: Path | str, *, exc_cls: type[Exception]) -> Path:
    if not isinstance(path, (str, Path)):
        raise exc_cls(f"Path must be str or Path, got {type(path).__name__}.")
    raw = str(path).strip()
    if not raw or "\x00" in raw:
        raise exc_cls(f"Invalid file path: {path!r}.")
    return Path(raw)


def _probe_audio_stream(file_path: Path, ffprobe_bin: str) -> tuple[int, int] | None:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels",
        "-of",
        "json",
        str(file_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        payload = json.loads(res.stdout)
        streams = payload.get("streams")
        if not isinstance(streams, list) or not streams:
            return None
        stream0 = streams[0]
        sr = int(stream0["sample_rate"])
        ch = int(stream0["channels"])
        if sr <= 0 or ch <= 0:
            return None
        return sr, ch
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _load_via_ffmpeg(file_path: Path) -> tuple[NDArray[np.float32], int]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise MissingDependencyError(_missing_ffmpeg_message(f"Decoding '{file_path.name}'"))

    ffprobe_bin = shutil.which("ffprobe")
    probed = _probe_audio_stream(file_path, ffprobe_bin) if ffprobe_bin is not None else None

    if probed is not None:
        sr, ch = probed
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(file_path),
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AudioProcessingError(
                f"ffmpeg failed while decoding '{file_path}': {exc}"
            ) from exc
        if res.returncode != 0:
            err = res.stderr.decode(errors="replace").strip()
            raise AudioProcessingError(
                f"ffmpeg failed to decode '{file_path}' (exit {res.returncode}): {err}"
            )
        usable = len(res.stdout) - (len(res.stdout) % (4 * ch))
        if usable == 0:
            return np.zeros((0, ch), dtype=np.float32), sr
        arr = np.frombuffer(res.stdout[:usable], dtype="<f4").reshape(-1, ch)
        return np.array(arr, dtype=np.float32, copy=True), sr

    # Temp WAV fallback when ffprobe is unavailable or returned incomplete metadata.
    with tempfile.TemporaryDirectory(prefix="podgen_decode_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(file_path),
            "-vn",
            "-f",
            "wav",
            "-acodec",
            "pcm_f32le",
            str(tmp_wav),
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AudioProcessingError(
                f"ffmpeg failed while decoding '{file_path}': {exc}"
            ) from exc
        if res.returncode != 0:
            err = res.stderr.decode(errors="replace").strip()
            raise AudioProcessingError(
                f"ffmpeg failed to decode '{file_path}' (exit {res.returncode}): {err}"
            )
        try:
            raw_data, raw_sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        except (sf.LibsndfileError, RuntimeError, OSError) as exc:
            raise AudioProcessingError(
                f"Failed to read decoded audio for '{file_path}': {exc}"
            ) from exc
        return np.asarray(raw_data, dtype=np.float32), int(raw_sr)


def load_audio(
    path: Path | str,
    *,
    target_sr: int | None = None,
    mono: bool = False,
) -> AudioBuffer:
    """Load an audio file into an immutable ``AudioBuffer`` via ``soundfile`` or ``ffmpeg``."""
    file_path = _validate_io_path(path, exc_cls=AudioProcessingError)
    if not isinstance(mono, bool):
        raise AudioProcessingError(f"mono must be a bool, got {mono!r}.")
    resolved_target_sr: int | None = None
    if target_sr is not None:
        resolved_target_sr = _require_int(target_sr, "target_sr", min_value=1)

    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    ext = file_path.suffix.lstrip(".").lower()
    samples: NDArray[np.float32]
    sr: int

    if ext == "m4a":
        samples, sr = _load_via_ffmpeg(file_path)
    else:
        try:
            raw_data, raw_sr = sf.read(str(file_path), dtype="float32", always_2d=True)
            samples = np.asarray(raw_data, dtype=np.float32)
            sr = int(raw_sr)
        except (sf.LibsndfileError, RuntimeError):
            samples, sr = _load_via_ffmpeg(file_path)

    if samples.ndim != 2:
        raise AudioProcessingError(
            f"Decoded audio '{file_path}' has unexpected shape {samples.shape}."
        )
    if samples.shape[1] > 2:
        samples = np.mean(samples.astype(np.float64), axis=1, keepdims=True).astype(np.float32)

    buf = AudioBuffer(samples=samples, sample_rate=sr)
    if mono and buf.num_channels > 1:
        buf = buf.to_mono()
    if resolved_target_sr is not None and buf.sample_rate != resolved_target_sr:
        buf = buf.resample(resolved_target_sr)
    return buf


def _clean_cli_metadata_value(value: str) -> str:
    """Normalize line endings and strip embedded NUL bytes for safe CLI metadata argv."""
    return value.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")


def _format_vorbis_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000.0))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    minutes = total_m % 60
    hours = total_m // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{ms:03d}"


def _build_ffmetadata(chapters: Sequence[ChapterMarker]) -> str:
    """Build FFMETADATA1 [CHAPTER] timing blocks for MP3/M4A containers.

    Global tags and chapter titles are passed via direct ``-metadata`` CLI arguments
    to avoid FFmpeg 6.x ``ffmetadec`` trailing-backslash line-continuation bugs.
    """
    lines: list[str] = [";FFMETADATA1"]
    for ch in chapters:
        start_ms = max(0, round(ch.start_s * 1000.0))
        end_ms = max(start_ms, round(ch.end_s * 1000.0))
        lines.extend(
            [
                "",
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
            ]
        )
    return "\n".join(lines) + "\n"


def _build_ffmpeg_metadata_args(
    *,
    fmt: str,
    metadata: EpisodeMetadata | None,
    chapters: Sequence[ChapterMarker],
) -> list[str]:
    args: list[str] = []
    if metadata is not None:
        meta_pairs: tuple[tuple[str, str | None], ...] = (
            ("title", metadata.title),
            ("artist", metadata.author or metadata.show),
            ("album", metadata.show),
            ("comment", metadata.description),
            ("date", metadata.date),
            ("language", metadata.language),
        )
        for key, val in meta_pairs:
            if val is not None:
                cleaned = _clean_cli_metadata_value(val)
                if cleaned:
                    args.extend(["-metadata", f"{key}={cleaned}"])

        if fmt == "m4a" and metadata.language:
            iso3 = _iso639_2_language(metadata.language)
            if iso3 is not None:
                args.extend(["-metadata:s:a:0", f"language={iso3}"])

    # FLAC, OGG Vorbis, and Opus read Vorbis CHAPTERxxx/CHAPTERxxxNAME comments deterministically
    # in FFmpeg 6.x. Passing them via CLI -metadata avoids FFMETADATA1 line-continuation bugs
    # on trailing backslashes and avoids oggenc's +1.000s rounding bug on [CHAPTER] blocks.
    if chapters and fmt in ("flac", "ogg", "opus"):
        for idx, ch in enumerate(chapters, start=1):
            args.extend(
                [
                    "-metadata",
                    f"CHAPTER{idx:03d}={_format_vorbis_timestamp(ch.start_s)}",
                    "-metadata",
                    f"CHAPTER{idx:03d}NAME={_clean_cli_metadata_value(ch.title)}",
                ]
            )
    elif chapters and fmt in ("mp3", "m4a"):
        for idx, ch in enumerate(chapters):
            args.extend(
                [
                    f"-metadata:c:{idx}",
                    f"title={_clean_cli_metadata_value(ch.title)}",
                ]
            )

    return args


def _export_via_soundfile(
    buffer: AudioBuffer,
    out_path: Path,
    *,
    fmt: str,
    sf_format: str,
    subtype: str | None,
    metadata: EpisodeMetadata | None,
) -> Path:
    tmp_out = out_path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{out_path.name}"
    open_kwargs: dict[str, Any] = {
        "mode": "w",
        "samplerate": buffer.sample_rate,
        "channels": buffer.num_channels,
        "format": sf_format,
    }
    if subtype is not None:
        open_kwargs["subtype"] = subtype

    try:
        with sf.SoundFile(str(tmp_out), **open_kwargs) as sf_obj:
            if metadata is not None:
                tag_pairs: tuple[tuple[str, str | None], ...] = (
                    ("title", metadata.title),
                    ("artist", metadata.author or metadata.show),
                    ("album", metadata.show),
                    ("comment", metadata.description),
                    ("date", metadata.date),
                )
                for attr, val in tag_pairs:
                    if val is not None:
                        cleaned = _clean_cli_metadata_value(val)
                        if cleaned:
                            try:
                                setattr(sf_obj, attr, cleaned)
                            except sf.LibsndfileError as exc:
                                logger.debug(
                                    "Container %s ignored unsupported tag %r: %s",
                                    fmt,
                                    attr,
                                    exc,
                                )
            sf_obj.write(buffer.samples)
        os.replace(tmp_out, out_path)
    except (sf.LibsndfileError, RuntimeError, OSError) as exc:
        _safe_unlink(tmp_out)
        raise AudioExportError(f"Failed to export '{out_path}' via soundfile: {exc}") from exc
    return out_path


def _codec_args_for_format(fmt: str) -> list[str]:
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", "192k", "-id3v2_version", "3"]
    if fmt == "m4a":
        return ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "ipod"]
    if fmt == "opus":
        return ["-c:a", "libopus", "-b:a", "128k"]
    if fmt == "flac":
        return ["-c:a", "flac", "-f", "flac"]
    if fmt == "ogg":
        return ["-c:a", "libvorbis", "-q:a", "5", "-f", "ogg"]
    raise AudioExportError(f"No ffmpeg codec configuration for format '.{fmt}'.")


def _export_via_ffmpeg(
    buffer: AudioBuffer,
    out_path: Path,
    *,
    fmt: str,
    ffmpeg_bin: str,
    metadata: EpisodeMetadata | None,
    chapters: Sequence[ChapterMarker],
) -> Path:
    tmp_out = out_path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{out_path.name}"
    use_chapter_meta_file = bool(chapters) and fmt in ("mp3", "m4a")
    meta_path: Path | None = (
        out_path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_ffmetadata.txt"
        if use_chapter_meta_file
        else None
    )
    codec_args = _codec_args_for_format(fmt)
    metadata_args = _build_ffmpeg_metadata_args(fmt=fmt, metadata=metadata, chapters=chapters)

    proc: subprocess.Popen[bytes] | None = None
    stderr_chunks: list[bytes] = []
    err_thread: threading.Thread | None = None

    try:
        chapter_input_args: list[str]
        if meta_path is not None:
            meta_path.write_text(_build_ffmetadata(chapters), encoding="utf-8")
            chapter_input_args = ["-i", str(meta_path), "-map", "0:a", "-map_chapters", "1"]
        else:
            chapter_input_args = ["-map", "0:a"]

        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(buffer.sample_rate),
            "-ac",
            str(buffer.num_channels),
            "-i",
            "pipe:0",
            *chapter_input_args,
            *metadata_args,
            *codec_args,
            str(tmp_out),
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        def _drain_stderr() -> None:
            if proc is not None and proc.stderr is not None:
                stderr_chunks.append(proc.stderr.read())

        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        err_thread.start()

        chunk_frames = max(1, _STREAM_CHUNK_BYTES // (4 * buffer.num_channels))
        if proc.stdin is not None:
            for start in range(0, buffer.num_frames, chunk_frames):
                chunk = np.ascontiguousarray(
                    buffer.samples[start : start + chunk_frames], dtype="<f4"
                )
                proc.stdin.write(chunk.tobytes())
            proc.stdin.flush()
            proc.stdin.close()

        proc.wait(timeout=_FFMPEG_TIMEOUT_S)
        err_thread.join(timeout=5.0)

        if proc.returncode != 0:
            err_msg = b"".join(stderr_chunks).decode(errors="replace").strip()
            _safe_unlink(tmp_out)
            raise AudioExportError(
                f"ffmpeg failed exporting '{out_path}' (exit {proc.returncode}): {err_msg}"
            )

        os.replace(tmp_out, out_path)
        return out_path

    except AudioExportError:
        _safe_unlink(tmp_out)
        raise
    except (BrokenPipeError, OSError, subprocess.TimeoutExpired) as exc:
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError):
                proc.wait()
        if err_thread is not None:
            err_thread.join(timeout=5.0)
        _safe_unlink(tmp_out)
        err_msg = b"".join(stderr_chunks).decode(errors="replace").strip()
        detail = f": {err_msg}" if err_msg else ""
        raise AudioExportError(f"ffmpeg failed exporting '{out_path}' ({exc}){detail}") from exc
    finally:
        if proc is not None and proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        if meta_path is not None:
            _safe_unlink(meta_path)


def export_audio(
    buffer: AudioBuffer,
    output_path: Path | str,
    *,
    metadata: EpisodeMetadata | None = None,
    chapters: Sequence[ChapterMarker] = (),
) -> Path:
    """Export an ``AudioBuffer`` to WAV/FLAC/OGG/OPUS/MP3/M4A atomically with tags and chapters."""
    if not isinstance(buffer, AudioBuffer):
        raise AudioExportError(f"export_audio expects an AudioBuffer, got {type(buffer).__name__}.")
    out_path = _validate_io_path(output_path, exc_cls=AudioExportError)

    fmt = out_path.suffix.lstrip(".").lower()
    if not fmt:
        raise AudioExportError(
            "Output path must include a file extension (.wav, .flac, .ogg, .mp3, .m4a, .opus)."
        )
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise AudioExportError(
            f"Unsupported export format '.{fmt}'; expected one of "
            f"{sorted(SUPPORTED_EXPORT_FORMATS)}."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    has_chapters = len(chapters) > 0

    if fmt == "wav":
        if has_chapters:
            logger.debug(
                "WAV container has no standard chapter table; skipping %d chapters.", len(chapters)
            )
        return _export_via_soundfile(
            buffer, out_path, fmt=fmt, sf_format="WAV", subtype="PCM_16", metadata=metadata
        )

    if fmt == "flac":
        if has_chapters and ffmpeg_bin is not None:
            return _export_via_ffmpeg(
                buffer,
                out_path,
                fmt=fmt,
                ffmpeg_bin=ffmpeg_bin,
                metadata=metadata,
                chapters=chapters,
            )
        if has_chapters:
            logger.warning("Exporting FLAC without ffmpeg: embedded chapters will be omitted.")
        return _export_via_soundfile(
            buffer, out_path, fmt=fmt, sf_format="FLAC", subtype="PCM_16", metadata=metadata
        )

    if fmt == "ogg":
        if has_chapters and ffmpeg_bin is not None:
            return _export_via_ffmpeg(
                buffer,
                out_path,
                fmt=fmt,
                ffmpeg_bin=ffmpeg_bin,
                metadata=metadata,
                chapters=chapters,
            )
        if has_chapters:
            logger.warning("Exporting OGG without ffmpeg: embedded chapters will be omitted.")
        return _export_via_soundfile(
            buffer, out_path, fmt=fmt, sf_format="OGG", subtype="VORBIS", metadata=metadata
        )

    if fmt == "opus":
        if ffmpeg_bin is not None:
            return _export_via_ffmpeg(
                buffer,
                out_path,
                fmt=fmt,
                ffmpeg_bin=ffmpeg_bin,
                metadata=metadata,
                chapters=chapters,
            )
        avail_formats = cast(dict[str, str], sf.available_formats())
        ogg_subtypes = (
            cast(dict[str, str], sf.available_subtypes("OGG")) if "OGG" in avail_formats else {}
        )
        if "OPUS" in ogg_subtypes:
            if has_chapters:
                logger.warning("Exporting OPUS without ffmpeg: embedded chapters will be omitted.")
            opus_buf = (
                buffer if buffer.sample_rate in _OPUS_SUPPORTED_RATES else buffer.resample(48000)
            )
            return _export_via_soundfile(
                opus_buf, out_path, fmt=fmt, sf_format="OGG", subtype="OPUS", metadata=metadata
            )
        raise MissingDependencyError(
            _missing_ffmpeg_message("Exporting to '.opus'", suggest_native=True)
        )

    if fmt == "mp3":
        if ffmpeg_bin is not None:
            return _export_via_ffmpeg(
                buffer,
                out_path,
                fmt=fmt,
                ffmpeg_bin=ffmpeg_bin,
                metadata=metadata,
                chapters=chapters,
            )
        avail_formats = cast(dict[str, str], sf.available_formats())
        if "MP3" in avail_formats:
            if has_chapters:
                logger.warning(
                    "Exporting MP3 via soundfile without ffmpeg: ID3v2 chapters will be omitted."
                )
            return _export_via_soundfile(
                buffer, out_path, fmt=fmt, sf_format="MP3", subtype=None, metadata=metadata
            )
        raise MissingDependencyError(
            _missing_ffmpeg_message("Exporting to '.mp3'", suggest_native=True)
        )

    # fmt == "m4a"
    if ffmpeg_bin is None:
        raise MissingDependencyError(
            _missing_ffmpeg_message("Exporting to '.m4a'", suggest_native=True)
        )
    return _export_via_ffmpeg(
        buffer,
        out_path,
        fmt=fmt,
        ffmpeg_bin=ffmpeg_bin,
        metadata=metadata,
        chapters=chapters,
    )


__all__ = [
    "SUPPORTED_EXPORT_FORMATS",
    "export_audio",
    "load_audio",
]
