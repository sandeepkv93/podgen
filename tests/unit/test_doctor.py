"""Unit tests for standalone PodGen environment diagnostics (podgen.doctor)."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

from podgen.doctor import DoctorCheck, DoctorReport, run_diagnostics

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _check_map(report: DoctorReport) -> dict[str, DoctorCheck]:
    return {check.name: check for check in report.checks}


def _patch_find_spec(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object | None],
) -> None:
    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None) -> Any:
        if name in overrides:
            return overrides[name]
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)


def test_import_doctor_has_zero_heavy_side_effects() -> None:
    """Importing podgen.doctor must not eagerly import torch, omnivoice, tn, click, or dotenv."""
    code = (
        "import ast, inspect, sys, podgen.doctor\n"
        "forbidden_runtime = ('torch', 'omnivoice', 'tn', 'click', 'dotenv')\n"
        "loaded = [m for m in forbidden_runtime if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
        "tree = ast.parse(inspect.getsource(podgen.doctor))\n"
        "top_imports = set()\n"
        "for node in tree.body:\n"
        "    if isinstance(node, ast.Import):\n"
        "        top_imports.update(a.name.split('.')[0] for a in node.names)\n"
        "    elif isinstance(node, ast.ImportFrom) and node.module:\n"
        "        top_imports.add(node.module.split('.')[0])\n"
        "non_stdlib = top_imports - sys.stdlib_module_names\n"
        "assert not non_stdlib, f'Non-stdlib top-level imports in doctor.py: {non_stdlib}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_healthy_offline_env_no_torch_no_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(
            total=100 * 1024**3,
            used=50 * 1024**3,
            free=50 * 1024**3,
        ),
    )
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("PODGEN_MODEL", raising=False)

    cache_path = tmp_path / "podgen_cache"
    report = run_diagnostics(cache_dir=cache_path)

    assert report.ok is True
    assert not cache_path.exists()

    checks = _check_map(report)
    assert set(checks.keys()) == {
        "python",
        "core_dependencies",
        "optional_extras",
        "accelerator",
        "ffmpeg",
        "tts_providers",
        "cache",
    }

    assert checks["python"].status == "ok"
    assert ">= 3.10" in checks["python"].summary

    assert checks["core_dependencies"].status == "ok"
    for fmt in ("WAV", "FLAC", "OGG"):
        assert fmt in checks["core_dependencies"].summary

    assert checks["optional_extras"].status == "warn"
    assert checks["optional_extras"].detail is not None
    assert 'pip install "podgen[omnivoice]"' in checks["optional_extras"].detail

    assert checks["accelerator"].status == "ok"
    assert "fake-provider" in checks["accelerator"].summary.lower()

    assert checks["ffmpeg"].status == "warn"
    assert "WAV/FLAC/OGG" in checks["ffmpeg"].summary
    assert checks["ffmpeg"].detail is not None
    assert "MP3/M4A/OPUS" in checks["ffmpeg"].detail
    assert "chapters" in checks["ffmpeg"].detail

    assert checks["tts_providers"].status == "ok"
    assert "fake" in checks["tts_providers"].summary

    assert checks["cache"].status == "ok"
    assert "not created yet" in checks["cache"].summary


def test_python_version_too_old_reports_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(sys, "version_info", (3, 9, 18, "final", 0))

    report = run_diagnostics(cache_dir=tmp_path / "cache")
    checks = _check_map(report)

    assert report.ok is False
    assert report.python_version == "3.9.18"
    assert checks["python"].status == "error"
    assert "3.9.18" in checks["python"].summary


def test_missing_core_dependency_and_soundfile_formats(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"yaml": None, "omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    report = run_diagnostics(cache_dir=tmp_path / "cache")
    checks = _check_map(report)

    assert report.ok is False
    assert checks["core_dependencies"].status == "error"
    assert "yaml" in checks["core_dependencies"].summary


def test_soundfile_without_optional_opus_mp3_still_ok(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    fake_sf = types.SimpleNamespace(
        available_formats=lambda: {"WAV": "WAV", "FLAC": "FLAC", "OGG": "OGG"},
        available_subtypes=lambda _fmt: {"VORBIS": "Vorbis"},
    )
    real_import_module = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "soundfile":
            return fake_sf
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    report = run_diagnostics(cache_dir=tmp_path / "cache")
    checks = _check_map(report)

    assert checks["core_dependencies"].status == "ok"
    assert "WAV, FLAC, OGG" in checks["core_dependencies"].summary
    assert checks["core_dependencies"].detail is not None
    assert "OPUS, MP3" in checks["core_dependencies"].detail


def test_optional_extras_installed_states(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    # All three installed
    _patch_find_spec(monkeypatch, {"omnivoice": object(), "torch": object(), "tn": object()})
    report_all = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=False)
    extras_all = _check_map(report_all)["optional_extras"]
    assert extras_all.status == "ok"
    assert "omnivoice" in extras_all.summary
    assert extras_all.detail is not None
    assert "All optional" in extras_all.detail

    # omnivoice + torch installed, tn missing -> still ok with tn hint
    _patch_find_spec(monkeypatch, {"omnivoice": object(), "torch": object(), "tn": None})
    report_no_tn = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=False)
    extras_no_tn = _check_map(report_no_tn)["optional_extras"]
    assert extras_no_tn.status == "ok"
    assert extras_no_tn.detail is not None
    assert "podgen[tn]" in extras_no_tn.detail

    # omnivoice installed, torch missing -> warn
    _patch_find_spec(monkeypatch, {"omnivoice": object(), "torch": None, "tn": None})
    report_no_torch = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=False)
    extras_no_torch = _check_map(report_no_torch)["optional_extras"]
    assert extras_no_torch.status == "warn"
    assert "torch is missing" in extras_no_torch.summary


def test_mocked_torch_cuda_and_cpu_and_driver_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": object(), "tn": None})

    # 1. Mocked CUDA GPU
    fake_cuda_torch = types.ModuleType("torch")
    fake_cuda_torch.__version__ = "2.5.1+cu124"  # type: ignore[attr-defined]
    fake_cuda_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda _idx: "NVIDIA GeForce RTX 4090",
    )
    fake_cuda_torch.xpu = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_cuda_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_torch)

    cuda_report = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=True)
    cuda_check = _check_map(cuda_report)["accelerator"]
    assert cuda_check.status == "ok"
    assert "device=cuda" in cuda_check.summary
    assert "dtype=float16" in cuda_check.summary
    assert cuda_check.detail is not None
    assert "RTX 4090" in cuda_check.detail
    assert "2.5.1+cu124" in cuda_check.detail

    # 2. Mocked CPU-only torch
    fake_cpu_torch = types.ModuleType("torch")
    fake_cpu_torch.__version__ = "2.5.1+cpu"  # type: ignore[attr-defined]
    fake_cpu_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_cpu_torch.xpu = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_cpu_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)

    cpu_report = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=True)
    cpu_check = _check_map(cpu_report)["accelerator"]
    assert cpu_check.status == "ok"
    assert "device=cpu" in cpu_check.summary
    assert "dtype=float32" in cpu_check.summary

    # 3. Broken GPU driver -> reports warn, does not crash
    broken_torch = types.ModuleType("torch")
    broken_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: (_ for _ in ()).throw(RuntimeError("CUDA driver broken"))
    )
    monkeypatch.setitem(sys.modules, "torch", broken_torch)

    broken_report = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=True)
    broken_check = _check_map(broken_report)["accelerator"]
    assert broken_check.status == "warn"
    assert "CUDA driver broken" in broken_check.summary
    assert broken_report.ok is True

    # 4. check_torch_devices=False skips probing broken torch completely
    skipped_report = run_diagnostics(cache_dir=tmp_path / "cache", check_torch_devices=False)
    skipped_check = _check_map(skipped_report)["accelerator"]
    assert skipped_check.status == "ok"
    assert "skipped" in skipped_check.summary.lower()


def test_mocked_ffmpeg_present_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})

    seen_timeouts: list[float | None] = []

    def _fake_which_both(name: str) -> str | None:
        if name == "ffmpeg":
            return "/usr/bin/ffmpeg"
        if name == "ffprobe":
            return "/usr/bin/ffprobe"
        return None

    def _fake_run_ok(
        cmd: list[str],
        *,
        capture_output: bool = False,
        text: bool = False,
        timeout: float | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(timeout)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers\n",
            stderr="",
        )

    monkeypatch.setattr(shutil, "which", _fake_which_both)
    monkeypatch.setattr(subprocess, "run", _fake_run_ok)

    report = run_diagnostics(cache_dir=tmp_path / "cache")
    ff = _check_map(report)["ffmpeg"]
    assert ff.status == "ok"
    assert "ffmpeg version 6.1.1" in ff.summary
    assert ff.detail is not None
    assert "/usr/bin/ffmpeg" in ff.detail
    assert "/usr/bin/ffprobe" in ff.detail
    assert seen_timeouts == [5.0]

    # ffmpeg present, ffprobe missing -> warn
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    report_no_probe = run_diagnostics(cache_dir=tmp_path / "cache")
    ff_no_probe = _check_map(report_no_probe)["ffmpeg"]
    assert ff_no_probe.status == "warn"
    assert "ffprobe" in ff_no_probe.summary.lower()

    # ffmpeg times out -> warn without crashing
    def _fake_run_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["/usr/bin/ffmpeg", "-version"], timeout=5.0)

    monkeypatch.setattr(shutil, "which", _fake_which_both)
    monkeypatch.setattr(subprocess, "run", _fake_run_timeout)
    report_timeout = run_diagnostics(cache_dir=tmp_path / "cache")
    ff_timeout = _check_map(report_timeout)["ffmpeg"]
    assert ff_timeout.status == "warn"
    assert "timed out" in ff_timeout.summary.lower()


def test_tts_providers_resilient_to_broken_entry_points(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    class _BrokenEP:
        name = "broken_plugin"

        def load(self) -> Any:
            raise ImportError("broken plugin dependency")

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": [_BrokenEP()] if group == "podgen.providers" else [],
    )

    report = run_diagnostics(cache_dir=tmp_path / "cache")
    prov = _check_map(report)["tts_providers"]
    assert prov.status == "ok"
    assert "fake" in prov.summary


def test_cache_existing_stats_and_env_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example")
    monkeypatch.setenv("PODGEN_MODEL", "custom/OmniVoice-test")

    cache_dir = tmp_path / "existing_cache"
    (cache_dir / "turns").mkdir(parents=True)
    (cache_dir / "prompts").mkdir(parents=True)
    (cache_dir / "turns" / "abc.wav").write_bytes(b"0" * 4096)
    (cache_dir / "prompts" / "def.pt").write_bytes(b"1" * 2048)

    report = run_diagnostics(cache_dir=cache_dir)
    cache_check = _check_map(report)["cache"]

    assert cache_check.status == "ok"
    assert "1 turns, 1 prompts" in cache_check.summary
    assert cache_check.detail is not None
    assert "HF_ENDPOINT=https://hf-mirror.example" in cache_check.detail
    assert "PODGEN_MODEL=custom/OmniVoice-test" in cache_check.detail


def test_cache_unwritable_and_low_disk_and_file_conflict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    # 1. Low disk space (< 500 MiB) -> warn, report still ok
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(
            total=10 * 1024**3,
            used=10 * 1024**3 - 128 * 1024**2,
            free=128 * 1024**2,
        ),
    )
    low_disk_report = run_diagnostics(cache_dir=tmp_path / "low_disk_cache")
    low_disk_check = _check_map(low_disk_report)["cache"]
    assert low_disk_check.status == "warn"
    assert "low free disk space" in low_disk_check.summary.lower()
    assert low_disk_report.ok is True

    # 2. Unwritable parent directory -> error, report.ok is False
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: _DiskUsage(total=50 * 1024**3, used=10 * 1024**3, free=40 * 1024**3),
    )
    monkeypatch.setattr(os, "access", lambda _path, _mode: False)
    unwritable_report = run_diagnostics(cache_dir=tmp_path / "ro_cache")
    unwritable_check = _check_map(unwritable_report)["cache"]
    assert unwritable_check.status == "error"
    assert "not writable" in unwritable_check.summary.lower()
    assert unwritable_report.ok is False

    # 3. Cache path is an existing regular file -> error
    monkeypatch.setattr(os, "access", lambda _path, _mode: True)
    file_conflict = tmp_path / "not_a_dir"
    file_conflict.write_text("oops", encoding="utf-8")
    conflict_report = run_diagnostics(cache_dir=file_conflict)
    conflict_check = _check_map(conflict_report)["cache"]
    assert conflict_check.status == "error"
    assert conflict_report.ok is False


def test_cache_dir_defaults_from_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    configured = tmp_path / "env_configured_cache"
    monkeypatch.setenv("PODGEN_CACHE_DIR", str(configured))

    report = run_diagnostics(cache_dir=None)
    cache_check = _check_map(report)["cache"]
    assert cache_check.status == "ok"
    assert str(configured.resolve()) in cache_check.summary


def test_serialization_immutability_and_format_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_find_spec(monkeypatch, {"omnivoice": None, "torch": None, "tn": None})
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    report = run_diagnostics(cache_dir=tmp_path / "cache")

    # Frozen dataclasses cannot be mutated
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.ok = False  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.checks[0].status = "error"  # type: ignore[misc]

    # .to_dict() is strictly JSON-serializable with expected schema
    payload = report.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["ok"] is True
    assert isinstance(decoded["python_version"], str)
    assert isinstance(decoded["platform"], str)
    assert isinstance(decoded["checks"], list)
    assert len(decoded["checks"]) == 7
    for item in decoded["checks"]:
        assert set(item.keys()) == {"name", "status", "summary", "detail"}
        assert item["status"] in {"ok", "warn", "error"}

    # format_text() renders clean human-readable output
    rendered = report.format_text()
    assert "PodGen Environment Diagnostics" in rendered
    assert f"Python: {report.python_version}" in rendered
    assert f"Platform: {report.platform}" in rendered
    assert "Overall: OK" in rendered
    assert "[OK]" in rendered
    assert "[WARN]" in rendered
    for check in report.checks:
        assert check.name in rendered
        assert check.summary in rendered

    # Failed report format_text() includes FAILED and [ERROR]
    failed_report = DoctorReport(
        ok=False,
        python_version="3.9.18",
        platform="TestOS",
        checks=(
            DoctorCheck(
                name="python",
                status="error",
                summary="Python 3.9.18 is unsupported",
                detail="Upgrade to Python 3.10+",
            ),
        ),
    )
    failed_text = failed_report.format_text()
    assert "Overall: FAILED (1 error, 0 warnings)" in failed_text
    assert "[ERROR] python: Python 3.9.18 is unsupported" in failed_text
    assert "        Upgrade to Python 3.10+" in failed_text
