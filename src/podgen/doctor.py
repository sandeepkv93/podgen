"""Standalone environment diagnostics for PodGen (`podgen doctor`).

Importing this module has strictly zero runtime side effects: only standard
library modules are imported at top level, and optional dependencies such as
``torch`` or ``omnivoice`` are probed lazily via ``importlib.util.find_spec``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

CheckStatus = Literal["ok", "warn", "error"]

_MIN_PYTHON: tuple[int, int] = (3, 10)
_MIN_FREE_DISK_BYTES: int = 500 * 1024 * 1024  # 500 MiB
_FFMPEG_PROBE_TIMEOUT_S: float = 5.0

_CORE_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("click", "click"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("soundfile", "soundfile"),
    ("yaml", "PyYAML"),
    ("dotenv", "python-dotenv"),
)

_REQUIRED_SOUNDFILE_FORMATS: tuple[str, ...] = ("WAV", "FLAC", "OGG")
_OPTIONAL_SOUNDFILE_FORMATS: tuple[str, ...] = ("OPUS", "MP3")

_STATUS_BADGES: dict[CheckStatus, str] = {
    "ok": "[OK]   ",
    "warn": "[WARN] ",
    "error": "[ERROR]",
}


@dataclass(frozen=True)
class DoctorCheck:
    """Single environment diagnostic check result."""

    name: str
    status: CheckStatus
    summary: str
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DoctorReport:
    """Aggregated PodGen environment diagnostic report."""

    ok: bool
    python_version: str
    platform: str
    checks: tuple[DoctorCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "ok": self.ok,
            "python_version": self.python_version,
            "platform": self.platform,
            "checks": [check.to_dict() for check in self.checks],
        }

    def format_text(self) -> str:
        """Render a clean human-readable terminal report."""
        error_count = sum(1 for c in self.checks if c.status == "error")
        warn_count = sum(1 for c in self.checks if c.status == "warn")

        if self.ok:
            if warn_count == 0:
                overall = "OK (all checks passed)"
            else:
                warn_label = "warning" if warn_count == 1 else "warnings"
                overall = f"OK ({warn_count} {warn_label})"
        else:
            err_label = "error" if error_count == 1 else "errors"
            warn_label = "warning" if warn_count == 1 else "warnings"
            overall = f"FAILED ({error_count} {err_label}, {warn_count} {warn_label})"

        lines: list[str] = [
            "PodGen Environment Diagnostics",
            f"Python: {self.python_version}",
            f"Platform: {self.platform}",
            f"Overall: {overall}",
            "",
        ]
        for check in self.checks:
            badge = _STATUS_BADGES[check.status]
            lines.append(f"{badge} {check.name}: {check.summary}")
            if check.detail:
                for detail_line in check.detail.splitlines():
                    lines.append(f"        {detail_line}")
        return "\n".join(lines)


def _safe_find_spec(module_name: str) -> bool:
    """Safely check whether ``module_name`` is importable without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return module_name in sys.modules


def _package_version(dist_names: tuple[str, ...]) -> str | None:
    """Look up an installed distribution version without importing the package."""
    for dist_name in dist_names:
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count using binary IEC units (B, KiB, MiB, GiB, TiB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    value = float(num_bytes)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}"
    return f"{num_bytes} B"


def _format_python_version() -> str:
    info = sys.version_info
    return f"{info[0]}.{info[1]}.{info[2]}"


def _check_python_version() -> DoctorCheck:
    py_ver = _format_python_version()
    current = (sys.version_info[0], sys.version_info[1])
    min_str = f"{_MIN_PYTHON[0]}.{_MIN_PYTHON[1]}"
    if current >= _MIN_PYTHON:
        return DoctorCheck(
            name="python",
            status="ok",
            summary=f"Python {py_ver} (>= {min_str} required)",
            detail=f"Executable: {sys.executable}",
        )
    return DoctorCheck(
        name="python",
        status="error",
        summary=f"Python {py_ver} is unsupported (>= {min_str} required)",
        detail=f"Executable: {sys.executable}. Upgrade to Python {min_str} or newer.",
    )


def _probe_soundfile_formats() -> tuple[list[str], list[str], str | None]:
    """Return ``(present_required, present_optional, error_message)`` for soundfile."""
    try:
        sf = importlib.import_module("soundfile")
        raw_formats = cast(dict[str, str], sf.available_formats())
        avail_formats = {str(key).upper() for key in raw_formats}
        ogg_subtypes: set[str] = set()
        if "OGG" in avail_formats:
            raw_subtypes = cast(dict[str, str], sf.available_subtypes("OGG"))
            ogg_subtypes = {str(key).upper() for key in raw_subtypes}
    except Exception as exc:
        return [], [], f"soundfile failed to initialize libsndfile: {type(exc).__name__}: {exc}"

    present_required = [fmt for fmt in _REQUIRED_SOUNDFILE_FORMATS if fmt in avail_formats]
    present_optional: list[str] = []
    if "OPUS" in ogg_subtypes or "OPUS" in avail_formats:
        present_optional.append("OPUS")
    if "MP3" in avail_formats:
        present_optional.append("MP3")
    return present_required, present_optional, None


def _check_core_dependencies() -> DoctorCheck:
    missing: list[str] = []
    version_parts: list[str] = []

    for mod_name, dist_name in _CORE_DEPENDENCIES:
        if _safe_find_spec(mod_name):
            ver = _package_version((dist_name, mod_name))
            version_parts.append(f"{mod_name}={ver}" if ver else mod_name)
        else:
            missing.append(mod_name)

    if missing:
        detail_lines = [
            f"Installed: {', '.join(version_parts) if version_parts else 'none'}",
            "Reinstall PodGen core dependencies with: pip install podgen (or uv sync).",
        ]
        return DoctorCheck(
            name="core_dependencies",
            status="error",
            summary=f"Missing core dependencies: {', '.join(missing)}",
            detail="\n".join(detail_lines),
        )

    present_req, present_opt, sf_error = _probe_soundfile_formats()
    if sf_error is not None:
        return DoctorCheck(
            name="core_dependencies",
            status="error",
            summary="Core packages found, but soundfile/libsndfile failed to load",
            detail=f"{sf_error}\nPackages: {', '.join(version_parts)}",
        )

    missing_req_formats = [fmt for fmt in _REQUIRED_SOUNDFILE_FORMATS if fmt not in present_req]
    missing_opt_formats = [fmt for fmt in _OPTIONAL_SOUNDFILE_FORMATS if fmt not in present_opt]
    all_native = [*present_req, *present_opt]
    native_str = ", ".join(all_native) if all_native else "none"

    detail_lines = [f"Packages: {', '.join(version_parts)}"]
    if missing_opt_formats:
        detail_lines.append(
            f"Optional native soundfile formats unavailable: {', '.join(missing_opt_formats)} "
            "(ffmpeg fallback can still encode them)."
        )

    if missing_req_formats:
        status: CheckStatus = "error" if "WAV" in missing_req_formats else "warn"
        return DoctorCheck(
            name="core_dependencies",
            status=status,
            summary=(
                f"All {len(_CORE_DEPENDENCIES)} core dependencies installed, "
                f"but soundfile is missing {', '.join(missing_req_formats)} "
                f"(native: {native_str})"
            ),
            detail="\n".join(detail_lines),
        )

    return DoctorCheck(
        name="core_dependencies",
        status="ok",
        summary=(
            f"All {len(_CORE_DEPENDENCIES)} core dependencies installed; "
            f"soundfile native formats: {native_str}"
        ),
        detail="\n".join(detail_lines),
    )


def _check_optional_extras() -> DoctorCheck:
    extras_spec: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("omnivoice", ("omnivoice",)),
        ("torch", ("torch",)),
        ("tn", ("WeTextProcessing", "tn")),
    )

    present: dict[str, bool] = {}
    labels: list[str] = []
    for mod_name, dist_names in extras_spec:
        found = _safe_find_spec(mod_name)
        present[mod_name] = found
        if found:
            ver = _package_version(dist_names)
            labels.append(f"{mod_name}={ver}" if ver else f"{mod_name}=installed")
        else:
            labels.append(f"{mod_name}=missing")

    if not present["omnivoice"]:
        detail_lines = [
            'Install OmniVoice TTS with: pip install "podgen[omnivoice]" '
            "(or uv sync --extra omnivoice).",
        ]
        if not present["tn"]:
            detail_lines.append(
                "Optional English/Chinese text normalization (--normalize-text): "
                'pip install "podgen[tn]" (or uv sync --extra tn).'
            )
        return DoctorCheck(
            name="optional_extras",
            status="warn",
            summary=f"omnivoice not installed ({', '.join(labels)})",
            detail="\n".join(detail_lines),
        )

    if not present["torch"]:
        return DoctorCheck(
            name="optional_extras",
            status="warn",
            summary=f"omnivoice installed but torch is missing ({', '.join(labels)})",
            detail='Install PyTorch with: pip install "podgen[omnivoice]" (or pip install torch).',
        )

    detail = (
        "All optional TTS and text normalization extras are installed."
        if present["tn"]
        else (
            "Optional 'tn' (WeTextProcessing) package is not installed; "
            'install with pip install "podgen[tn]" if using --normalize-text for en/zh.'
        )
    )
    return DoctorCheck(
        name="optional_extras",
        status="ok",
        summary=f"OmniVoice TTS available ({', '.join(labels)})",
        detail=detail,
    )


def _describe_torch_device(device: str) -> str | None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    parts: list[str] = []
    torch_ver = getattr(torch_mod, "__version__", None)
    if isinstance(torch_ver, str) and torch_ver:
        parts.append(f"torch={torch_ver}")
    try:
        if device == "cuda":
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None:
                count_fn = getattr(cuda_mod, "device_count", None)
                name_fn = getattr(cuda_mod, "get_device_name", None)
                count = int(count_fn()) if callable(count_fn) else 0
                if count > 0 and callable(name_fn):
                    parts.append(f"CUDA devices={count} ({name_fn(0)})")
                elif count > 0:
                    parts.append(f"CUDA devices={count}")
        elif device == "xpu":
            xpu_mod = getattr(torch_mod, "xpu", None)
            if xpu_mod is not None:
                count_fn = getattr(xpu_mod, "device_count", None)
                name_fn = getattr(xpu_mod, "get_device_name", None)
                count = int(count_fn()) if callable(count_fn) else 0
                if count > 0 and callable(name_fn):
                    parts.append(f"XPU devices={count} ({name_fn(0)})")
                elif count > 0:
                    parts.append(f"XPU devices={count}")
        elif device == "mps":
            parts.append("Apple Silicon MPS detected (float32 default for numerical stability)")
        elif device == "cpu":
            parts.append("No GPU accelerator detected; using CPU float32")
    except Exception as exc:
        parts.append(f"device metadata unavailable ({type(exc).__name__}: {exc})")
    return "; ".join(parts) if parts else None


def _check_accelerator(*, check_torch_devices: bool) -> DoctorCheck:
    if not check_torch_devices:
        return DoctorCheck(
            name="accelerator",
            status="ok",
            summary="PyTorch accelerator probe skipped (check_torch_devices=False)",
            detail="Enable check_torch_devices=True to inspect CUDA/XPU/MPS/CPU resolution.",
        )

    if not _safe_find_spec("torch"):
        return DoctorCheck(
            name="accelerator",
            status="ok",
            summary="PyTorch not installed (CPU / fake-provider mode only)",
            detail=(
                'Install PyTorch via pip install "podgen[omnivoice]" to enable '
                "neural TTS inference on GPU or CPU."
            ),
        )

    try:
        from podgen.tts.omnivoice import resolve_device_and_dtype

        device, dtype = resolve_device_and_dtype("auto", "auto")
    except Exception as exc:
        return DoctorCheck(
            name="accelerator",
            status="warn",
            summary=f"Accelerator probe failed: {type(exc).__name__}: {exc}",
            detail=(
                "Check GPU drivers and PyTorch installation, or force CPU execution "
                "with '--device cpu --dtype float32'."
            ),
        )

    detail = _describe_torch_device(device)
    return DoctorCheck(
        name="accelerator",
        status="ok",
        summary=f"Resolved device={device}, dtype={dtype}",
        detail=detail,
    )


def _check_ffmpeg() -> DoctorCheck:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")

    if ffmpeg_bin is None:
        ffprobe_note = f"ffprobe found at {ffprobe_bin}" if ffprobe_bin else "ffprobe not found"
        return DoctorCheck(
            name="ffmpeg",
            status="warn",
            summary="ffmpeg not found on PATH (native WAV/FLAC/OGG still work)",
            detail=(
                f"{ffprobe_note}. MP3/M4A/OPUS export and embedded FLAC/OGG chapters "
                "require ffmpeg on PATH."
            ),
        )

    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            timeout=_FFMPEG_PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return DoctorCheck(
            name="ffmpeg",
            status="warn",
            summary=f"ffmpeg found at {ffmpeg_bin} but timed out running '-version'",
            detail=f"Timed out after {_FFMPEG_PROBE_TIMEOUT_S:.0f}s; check binary permissions or health.",
        )
    except OSError as exc:
        return DoctorCheck(
            name="ffmpeg",
            status="warn",
            summary=f"ffmpeg found at {ffmpeg_bin} but failed to execute: {exc}",
            detail="Native WAV/FLAC/OGG export still works without ffmpeg.",
        )

    if proc.returncode != 0:
        err_line = (proc.stderr or proc.stdout or "").strip().splitlines()
        snippet = err_line[0] if err_line else f"exit code {proc.returncode}"
        return DoctorCheck(
            name="ffmpeg",
            status="warn",
            summary=f"ffmpeg returned exit code {proc.returncode}",
            detail=f"Binary: {ffmpeg_bin}; output: {snippet}",
        )

    raw_output = (proc.stdout or proc.stderr or "").strip()
    first_line = raw_output.splitlines()[0].strip() if raw_output else "ffmpeg available"

    if ffprobe_bin is None:
        return DoctorCheck(
            name="ffmpeg",
            status="warn",
            summary=f"{first_line} (ffprobe not found on PATH)",
            detail=f"ffmpeg={ffmpeg_bin}; install ffprobe alongside ffmpeg for full media probing.",
        )

    return DoctorCheck(
        name="ffmpeg",
        status="ok",
        summary=first_line,
        detail=f"ffmpeg={ffmpeg_bin}; ffprobe={ffprobe_bin}",
    )


def _check_tts_providers() -> DoctorCheck:
    try:
        from podgen.tts.registry import ProviderRegistry

        providers = ProviderRegistry().available_providers()
    except Exception as exc:
        return DoctorCheck(
            name="tts_providers",
            status="error",
            summary=f"Failed to probe TTS providers: {type(exc).__name__}: {exc}",
            detail="Check installed 'podgen.providers' entry points.",
        )

    available = sorted(name for name, is_avail in providers.items() if is_avail)
    unavailable = sorted(name for name, is_avail in providers.items() if not is_avail)

    if not available:
        return DoctorCheck(
            name="tts_providers",
            status="error",
            summary="No TTS providers are currently available",
            detail=(
                f"Unavailable providers: {', '.join(unavailable)}"
                if unavailable
                else "No providers registered."
            ),
        )

    summary = f"Available: {', '.join(available)}"
    if unavailable:
        summary = f"{summary}; unavailable: {', '.join(unavailable)}"
        detail = (
            "Unavailable providers require their optional dependencies "
            '(e.g. pip install "podgen[omnivoice]").'
        )
    else:
        detail = "All registered TTS providers are ready."

    return DoctorCheck(
        name="tts_providers",
        status="ok",
        summary=summary,
        detail=detail,
    )


def _find_existing_ancestor_dir(path: Path) -> tuple[Path | None, str | None]:
    """Return ``(existing_dir, error_message)`` without modifying the filesystem."""
    current = path
    while True:
        if current.exists():
            if current.is_dir():
                return current, None
            return None, f"Path '{current}' exists and is not a directory."
        parent = current.parent
        if parent == current:
            return None, f"No existing parent directory found for '{path}'."
        current = parent


def _env_settings_note() -> str | None:
    entries: list[str] = []
    for key in ("HF_ENDPOINT", "PODGEN_MODEL"):
        val = os.environ.get(key, "").strip()
        if val:
            entries.append(f"{key}={val}")
    if not entries:
        return None
    return f"Env: {', '.join(entries)}"


def _check_cache(cache_dir: Path | str | None) -> DoctorCheck:
    settings_error: str | None = None

    if cache_dir is not None:
        if isinstance(cache_dir, str):
            stripped = cache_dir.strip()
            if not stripped:
                return DoctorCheck(
                    name="cache",
                    status="error",
                    summary="Invalid empty cache_dir provided",
                    detail=_env_settings_note(),
                )
            target_dir = Path(stripped)
        else:
            target_dir = cache_dir
    else:
        try:
            from podgen.config import load_settings

            target_dir = load_settings().cache_dir
        except Exception as exc:
            settings_error = f"Failed to load settings ({type(exc).__name__}: {exc})"
            raw_env_cache = os.environ.get("PODGEN_CACHE_DIR", "").strip()
            target_dir = Path(raw_env_cache) if raw_env_cache else Path(".podgen_cache")

    resolved_dir = target_dir.expanduser().resolve()
    env_note = _env_settings_note()

    probe_dir, ancestor_error = _find_existing_ancestor_dir(resolved_dir)
    if ancestor_error is not None or probe_dir is None:
        detail_parts = [p for p in (ancestor_error, settings_error, env_note) if p]
        return DoctorCheck(
            name="cache",
            status="error",
            summary=f"Cache path '{resolved_dir}' is unusable",
            detail="\n".join(detail_parts) if detail_parts else None,
        )

    cache_stats_summary = "not created yet"
    stats_error: str | None = None
    if resolved_dir.is_dir():
        try:
            from podgen.cache import PodgenCache

            stats = PodgenCache(resolved_dir).stats()
            cache_stats_summary = (
                f"{stats.turn_entries} turns, {stats.prompt_entries} prompts, "
                f"{_format_bytes(stats.total_bytes)}"
            )
        except Exception as exc:
            stats_error = f"Failed to read cache stats: {type(exc).__name__}: {exc}"

    writable = os.access(probe_dir, os.W_OK | os.X_OK)

    free_bytes: int | None = None
    disk_error: str | None = None
    try:
        usage = shutil.disk_usage(probe_dir)
        free_bytes = int(usage.free)
    except OSError as exc:
        disk_error = f"Failed to query disk usage for '{probe_dir}': {exc}"

    detail_lines: list[str] = []
    if probe_dir == resolved_dir:
        detail_lines.append(
            f"Directory '{resolved_dir}' is {'writable' if writable else 'NOT writable'}."
        )
    else:
        detail_lines.append(
            f"Parent directory '{probe_dir}' is {'writable' if writable else 'NOT writable'}."
        )
    if free_bytes is not None:
        detail_lines.append(f"Free disk space on '{probe_dir}': {_format_bytes(free_bytes)}.")
    if settings_error:
        detail_lines.append(settings_error)
    if stats_error:
        detail_lines.append(stats_error)
    if disk_error:
        detail_lines.append(disk_error)
    if env_note:
        detail_lines.append(env_note)

    if (
        not writable
        or settings_error is not None
        or stats_error is not None
        or disk_error is not None
    ):
        reasons: list[str] = []
        if not writable:
            reasons.append(f"'{probe_dir}' is not writable")
        if settings_error is not None:
            reasons.append("settings error")
        if stats_error is not None:
            reasons.append("cache stats error")
        if disk_error is not None:
            reasons.append("disk usage error")
        return DoctorCheck(
            name="cache",
            status="error",
            summary=f"{resolved_dir} ({cache_stats_summary}; {', '.join(reasons)})",
            detail="\n".join(detail_lines),
        )

    assert free_bytes is not None
    if free_bytes < _MIN_FREE_DISK_BYTES:
        return DoctorCheck(
            name="cache",
            status="warn",
            summary=(
                f"{resolved_dir} ({cache_stats_summary}; "
                f"low free disk space: {_format_bytes(free_bytes)} < 500.0 MiB)"
            ),
            detail="\n".join(detail_lines),
        )

    return DoctorCheck(
        name="cache",
        status="ok",
        summary=f"{resolved_dir} ({cache_stats_summary}; {_format_bytes(free_bytes)} free)",
        detail="\n".join(detail_lines),
    )


def run_diagnostics(
    *,
    cache_dir: Path | str | None = None,
    check_torch_devices: bool = True,
) -> DoctorReport:
    """Run PodGen environment diagnostics without mutating disk or environment state."""
    checks = (
        _check_python_version(),
        _check_core_dependencies(),
        _check_optional_extras(),
        _check_accelerator(check_torch_devices=check_torch_devices),
        _check_ffmpeg(),
        _check_tts_providers(),
        _check_cache(cache_dir),
    )
    ok = all(check.status != "error" for check in checks)
    return DoctorReport(
        ok=ok,
        python_version=_format_python_version(),
        platform=platform.platform(),
        checks=checks,
    )


__all__ = [
    "DoctorCheck",
    "DoctorReport",
    "run_diagnostics",
]
