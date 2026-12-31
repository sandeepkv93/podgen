"""Unit tests for PodGen v2.0 Click CLI, precedence, bounds, and import purity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from podgen import __version__
from podgen.cli import cli


def test_legacy_v1_flags_rejected_with_exit_2_and_migration_hint() -> None:
    runner = CliRunner()
    for args in (
        ["-s", "script.txt"],
        ["--script", "script.txt"],
        ["--script=script.txt"],
        ["--speaker-map", "Alex=host_male"],
        ["--preview-voices"],
        ["--export-json", "out.json"],
    ):
        res = runner.invoke(cli, args)
        assert res.exit_code == 2
        assert "v2.0" in res.output
        assert "podgen generate" in res.output


def test_cli_precedence_does_not_clobber_env_or_frontmatter(
    tmp_path: Path, monkeypatch: object
) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "PODGEN_PROVIDER=fake\nPODGEN_SPEED=1.5\nPODGEN_TARGET_LUFS=-17.5\n",
        encoding="utf-8",
    )

    script = tmp_path / "ep.md"
    script.write_text(
        "---\n"
        "title: Precedence Test\n"
        "denoise: false\n"
        "voices:\n"
        "  Alex:\n"
        "    mode: design\n"
        "    preset: host_male\n"
        "---\n"
        "Alex: Testing that omitted CLI options preserve env and frontmatter.\n",
        encoding="utf-8",
    )

    runner = CliRunner()
    out_wav = tmp_path / "ep.wav"
    res = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "-o",
            str(out_wav),
            "--voice",
            "Ben=cohost_female",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_wav.is_file()
    assert "-17.5 LUFS" in res.output


def test_default_denoise_propagates_from_frontmatter_to_cli_and_cast_voices(
    tmp_path: Path, monkeypatch: object
) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    monkeypatch.chdir(tmp_path)

    script = tmp_path / "fm.md"
    script.write_text(
        "---\n"
        "denoise: false\n"
        "---\n"
        "Alex: First speaker using cast file.\n"
        "Ben: Second speaker using CLI voice.\n",
        encoding="utf-8",
    )
    cast = tmp_path / "cast.yaml"
    cast.write_text("Alex: host_male\n", encoding="utf-8")

    captured: dict[str, bool] = {}
    from podgen.pipeline import PodcastPipeline

    orig_run = PodcastPipeline.run

    def _spy_run(self: PodcastPipeline, *args: object, **kwargs: object) -> object:
        cli_voices = kwargs.get("cli_voices")
        cast_voices = kwargs.get("cast_voices")
        if isinstance(cast_voices, dict) and "Alex" in cast_voices:
            captured["Alex"] = cast_voices["Alex"].denoise
        if isinstance(cli_voices, dict) and "Ben" in cli_voices:
            captured["Ben"] = cli_voices["Ben"].denoise
        return orig_run(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PodcastPipeline, "run", _spy_run)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voices",
            str(cast),
            "--voice",
            "Ben=deep_male",
            "-o",
            str(tmp_path / "out.wav"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured == {"Alex": False, "Ben": False}


def test_cli_validate_strict_export_json_and_invalid_instruct(tmp_path: Path) -> None:
    script = tmp_path / "warn.txt"
    script.write_text("Alex: Hi [laughter].\n", encoding="utf-8")
    exported = tmp_path / "ast.json"

    runner = CliRunner()
    res_ok = runner.invoke(
        cli,
        [
            "validate",
            str(script),
            "--voice",
            "Alex=design:male, low pitch",
            "--export-json",
            str(exported),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "Speakers: 1 (Alex)" in res_ok.output
    assert exported.is_file()
    data = json.loads(exported.read_text(encoding="utf-8"))
    assert data["items"][0]["text"] == "Hi [laughter]."

    res_strict = runner.invoke(cli, ["validate", str(script), "--strict"])
    assert res_strict.exit_code == 1
    assert "NONVERBAL_SHORT_TURN" in res_strict.output

    # Invalid closed-vocab token rejected cleanly
    res_bad = runner.invoke(
        cli,
        ["validate", str(script), "--voice", "Alex=design:warm, calm"],
    )
    assert res_bad.exit_code == 1
    assert "Invalid voice design token" in res_bad.output


def test_cli_voices_and_voice_create_with_audition(tmp_path: Path) -> None:
    runner = CliRunner()
    res_text = runner.invoke(cli, ["voices"])
    assert res_text.exit_code == 0
    assert "fake" in res_text.output
    assert "omnivoice" in res_text.output
    assert "host_male" in res_text.output

    res_json = runner.invoke(cli, ["voices", "--json"])
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["providers"]["fake"] is True
    assert len(payload["presets"]) == 17
    assert len(payload["closed_vocabulary"]) == 6

    pt_out = tmp_path / "custom.pt"
    aud_wav = tmp_path / "audition.wav"
    res_vc = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--design",
            "female, young adult, moderate pitch, british accent",
            "--seed",
            "42",
            "-o",
            str(pt_out),
            "--audition",
            str(aud_wav),
        ],
    )
    assert res_vc.exit_code == 0, res_vc.output
    assert pt_out.is_file()
    assert aud_wav.is_file()
    pt_data = json.loads(pt_out.read_text(encoding="utf-8"))
    assert pt_data["podgen_fake_voice_profile"] == 1

    # Conflicting source flags fail
    res_conflict = runner.invoke(
        cli,
        ["voice-create", "--preset", "host_male", "--design", "male", "-o", str(pt_out)],
    )
    assert res_conflict.exit_code == 1

    # Clone voice-create
    ref_wav = tmp_path / "ref.wav"
    t = np.arange(24000 * 2, dtype=np.float64) / 24000.0
    sf.write(str(ref_wav), (0.2 * np.sin(2.0 * np.pi * 170.0 * t)).astype(np.float32), 24000)
    clone_pt = tmp_path / "clone.pt"
    res_clone = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--ref-audio",
            str(ref_wav),
            "--ref-text",
            "Hello there.",
            "-o",
            str(clone_pt),
        ],
    )
    assert res_clone.exit_code == 0, res_clone.output
    assert clone_pt.is_file()


def test_cli_generate_example_script_bounds_and_comma_windows_voice(
    tmp_path: Path, repo_root: Path
) -> None:
    runner = CliRunner()
    out_wav = tmp_path / "example.wav"
    voices_dir = tmp_path / "exported_voices"
    res = runner.invoke(
        cli,
        [
            "generate",
            str(repo_root / "example_script.txt"),
            "--provider",
            "fake",
            "--voice",
            "Alex=design:male, low pitch, british accent",
            "--cache-dir",
            str(tmp_path / ".podgen_cache"),
            "--save-voices-dir",
            str(voices_dir),
            "--chapter-split",
            "-o",
            str(out_wav),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_wav.is_file()
    assert (voices_dir / "Alex.pt").is_file()
    assert (voices_dir / "Ben.pt").is_file()
    assert (tmp_path / "example_00_opening.wav").is_file()

    # Invalid numeric bounds exit 2
    for bad_flag in (
        ["--speed", "10.0"],
        ["--num-step", "0"],
        ["--seed", "-1"],
        ["--target-lufs", "-2.0"],
    ):
        r_bad = runner.invoke(
            cli,
            ["generate", str(repo_root / "example_script.txt"), *bad_flag, "-o", str(out_wav)],
        )
        assert r_bad.exit_code == 2


def test_subprocess_import_purity_and_cli_version(tmp_path: Path, repo_root: Path) -> None:
    # 1. `import podgen` has zero torch, omnivoice, tn, click, or dotenv in sys.modules
    proc_api = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, podgen; "
                "bad = [m for m in ('torch', 'omnivoice', 'tn', 'click', 'dotenv') if m in sys.modules]; "
                "assert not bad, bad; "
                "print(podgen.__version__)"
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_api.returncode == 0, proc_api.stderr
    assert proc_api.stdout.strip() == __version__ == "2.1.0"

    # 2. `podgen validate`, `podgen voices`, and `podgen schema` never import torch or omnivoice
    script = repo_root / "example_script.txt"
    proc_cli = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from click.testing import CliRunner; "
                "from podgen.cli import cli; "
                "r1 = CliRunner().invoke(cli, ['--help']); assert r1.exit_code == 0; "
                "r2 = CliRunner().invoke(cli, ['voices', '--json']); assert r2.exit_code == 0; "
                f"r3 = CliRunner().invoke(cli, ['validate', {str(script)!r}]); assert r3.exit_code == 0; "
                "r4 = CliRunner().invoke(cli, ['schema', 'script']); assert r4.exit_code == 0; "
                "bad = [m for m in ('torch', 'omnivoice', 'tn', 'dotenv') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cli.returncode == 0, proc_cli.stderr


def test_cli_intro_music_none_overrides_missing_script_music(tmp_path: Path) -> None:
    script = tmp_path / "music.txt"
    script.write_text(
        "Intro Music: nonexistent_intro.mp3\n"
        "\n"
        "Alex: Hello world, testing CLI music override precedence.\n",
        encoding="utf-8",
    )
    out_wav = tmp_path / "no_music.wav"
    runner = CliRunner()

    res_fail = runner.invoke(
        cli,
        ["generate", str(script), "--provider", "fake", "--no-cache", "-o", str(out_wav)],
    )
    assert res_fail.exit_code == 1
    assert "intro_music" in res_fail.output

    res_ok = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "--intro-music",
            "none",
            "-o",
            str(out_wav),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert out_wav.is_file()


def test_cli_voice_create_validation_and_synthesis_options(
    tmp_path: Path, monkeypatch: object
) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    runner = CliRunner()
    pt_out = tmp_path / "voice.pt"

    # --ref-text without --ref-audio must fail fast.
    res_bad = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--preset",
            "host_male",
            "--ref-text",
            "Should not be allowed",
            "-o",
            str(pt_out),
        ],
    )
    assert res_bad.exit_code == 1
    assert "--ref-text" in res_bad.output
    assert not pt_out.exists()

    # Forward --num-step, --guidance-scale, --no-denoise, and PODGEN_NUM_STEP env.
    captured: dict[str, object] = {}
    import podgen.cli as cli_mod

    orig_create = cli_mod._create_provider

    def _spy_create(provider_name: str, **kwargs: object) -> object:
        captured.update(kwargs)
        return orig_create(provider_name, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_mod, "_create_provider", _spy_create)
    monkeypatch.setenv("PODGEN_NUM_STEP", "16")

    res_env = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--preset",
            "host_male",
            "--no-denoise",
            "--guidance-scale",
            "3.5",
            "-o",
            str(pt_out),
        ],
    )
    assert res_env.exit_code == 0, res_env.output
    assert captured["num_step"] == 16
    assert captured["guidance_scale"] == 3.5

    res_flag = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--preset",
            "host_male",
            "--num-step",
            "24",
            "-o",
            str(pt_out),
        ],
    )
    assert res_flag.exit_code == 0, res_flag.output
    assert captured["num_step"] == 24


def test_cli_cache_inspect_and_selective_clear(tmp_path: Path) -> None:
    runner = CliRunner()
    cache_dir = tmp_path / ".podgen_cache"
    script = tmp_path / "ep.txt"
    script.write_text(
        "Alex: Caching test turn with enough clean words for anchor.\n", encoding="utf-8"
    )
    out_wav = tmp_path / "out.wav"

    res_gen = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out_wav),
        ],
    )
    assert res_gen.exit_code == 0, res_gen.output

    # Text info
    res_info = runner.invoke(cli, ["cache", "--cache-dir", str(cache_dir)])
    assert res_info.exit_code == 0, res_info.output
    assert "Turns: 1" in res_info.output
    assert "Prompts: 1" in res_info.output

    # JSON info
    res_json = runner.invoke(cli, ["cache", "--cache-dir", str(cache_dir), "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["turn_entries"] == 1
    assert payload["prompt_entries"] == 1
    assert payload["total_bytes"] > 0

    # Invalid flag combos fail cleanly
    res_no_clear = runner.invoke(cli, ["cache", "--cache-dir", str(cache_dir), "--turns-only"])
    assert res_no_clear.exit_code == 1
    res_both = runner.invoke(
        cli, ["cache", "--cache-dir", str(cache_dir), "--clear", "--turns-only", "--prompts-only"]
    )
    assert res_both.exit_code == 1

    # Clear turns only
    res_clear_turns = runner.invoke(
        cli, ["cache", "--cache-dir", str(cache_dir), "--clear", "--turns-only", "--json"]
    )
    assert res_clear_turns.exit_code == 0, res_clear_turns.output
    p_turns = json.loads(res_clear_turns.output)
    assert p_turns["removed_files"] >= 2
    assert p_turns["turn_entries"] == 0
    assert p_turns["prompt_entries"] == 1

    # Clear remaining prompts
    res_clear_all = runner.invoke(cli, ["cache", "--cache-dir", str(cache_dir), "--clear"])
    assert res_clear_all.exit_code == 0, res_clear_all.output
    assert "remaining: 0 turns, 0 prompts" in res_clear_all.output


def test_cli_generate_transcript_and_show_notes_flags(tmp_path: Path) -> None:
    runner = CliRunner()
    script = tmp_path / "ep.md"
    script.write_text(
        "---\n"
        "title: CLI Transcript Test\n"
        "show: Dev Cast\n"
        "---\n"
        "@chapter Intro\n"
        "Alex: Hello from the CLI test episode.\n"
        "Ben: Exporting all transcript formats and show notes.\n",
        encoding="utf-8",
    )
    out_wav = tmp_path / "episode.wav"
    notes_md = tmp_path / "notes.md"

    res = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_wav),
            "--transcript",
            "vtt,srt",
            "--transcript",
            "json,md",
            "--show-notes",
            str(notes_md),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "episode.vtt").is_file()
    assert (tmp_path / "episode.srt").is_file()
    assert (tmp_path / "episode.transcript.json").is_file()
    assert (tmp_path / "episode.transcript.md").is_file()
    assert notes_md.is_file()
    assert "Exported 4 transcript file(s) (json, md, srt, vtt)." in res.output
    assert f"Exported show notes to {notes_md}." in res.output

    # --quiet suppresses export summary lines while still writing files
    out_wav_q = tmp_path / "quiet_ep.wav"
    notes_q = tmp_path / "quiet_notes.md"
    res_q = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-q",
            "-o",
            str(out_wav_q),
            "--transcript",
            "vtt",
            "--show-notes",
            str(notes_q),
        ],
    )
    assert res_q.exit_code == 0, res_q.output
    assert res_q.output == ""
    assert (tmp_path / "quiet_ep.vtt").is_file()
    assert notes_q.is_file()

    # Invalid transcript format exits with code 1 and clear error
    res_bad = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(tmp_path / "bad.wav"),
            "--transcript",
            "vtt,bogus",
        ],
    )
    assert res_bad.exit_code == 1
    assert "Unsupported transcript format" in res_bad.output


def test_cli_doctor_text_json_and_failure_exit_code(tmp_path: Path, monkeypatch: object) -> None:
    from pytest import MonkeyPatch

    from podgen.doctor import DoctorCheck, DoctorReport

    assert isinstance(monkeypatch, MonkeyPatch)
    runner = CliRunner()
    cache_dir = tmp_path / "doctor_cache"

    res_text = runner.invoke(cli, ["doctor", "--cache-dir", str(cache_dir)])
    assert res_text.exit_code == 0, res_text.output
    assert "PodGen Environment Diagnostics" in res_text.stdout
    assert "core_dependencies" in res_text.stdout

    res_json = runner.invoke(cli, ["doctor", "--cache-dir", str(cache_dir), "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["ok"] is True
    assert isinstance(payload["checks"], list)
    assert any(c["name"] == "cache" for c in payload["checks"])

    # When diagnostics report ok=False, `podgen doctor` exits with code 1.
    import podgen.doctor as doctor_mod

    failing_report = DoctorReport(
        ok=False,
        python_version="3.12.0",
        platform="test-platform",
        checks=(DoctorCheck(name="python", status="error", summary="Simulated error"),),
    )
    monkeypatch.setattr(doctor_mod, "run_diagnostics", lambda **_: failing_report)
    res_fail = runner.invoke(cli, ["doctor", "--json"])
    assert res_fail.exit_code == 1
    fail_payload = json.loads(res_fail.stdout)
    assert fail_payload["ok"] is False
    assert fail_payload["checks"][0]["status"] == "error"


def test_cli_generate_dry_run_without_out_json_and_zero_provider_loads(
    tmp_path: Path, monkeypatch: object
) -> None:
    from pytest import MonkeyPatch

    from podgen.tts.registry import ProviderRegistry

    assert isinstance(monkeypatch, MonkeyPatch)
    runner = CliRunner()
    script = tmp_path / "dry.txt"
    script.write_text(
        "@chapter Opening\n"
        "Alex: Welcome back to our dry run execution planner demonstration.\n"
        "Ben: Zero model weights should ever be loaded during dry run.\n",
        encoding="utf-8",
    )

    # Missing -o without --dry-run must exit 2 with clear UsageError message.
    res_no_out = runner.invoke(cli, ["generate", str(script), "--provider", "fake"])
    assert res_no_out.exit_code == 2
    assert "--dry-run" in res_no_out.output

    # Guard ProviderRegistry.create to assert 0 provider instantiations during --dry-run.
    def _forbid_create(self: ProviderRegistry, name: str, **kwargs: object) -> object:
        raise AssertionError(f"Dry-run must not instantiate provider '{name}' ({kwargs})")

    monkeypatch.setattr(ProviderRegistry, "create", _forbid_create)

    res_text = runner.invoke(
        cli,
        ["generate", str(script), "--provider", "fake", "--dry-run"],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "PodGen Execution Plan (dry-run)" in res_text.stdout
    assert "Alex" in res_text.stdout
    assert "Ben" in res_text.stdout

    res_json = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--dry-run",
            "--json",
            "--transcript",
            "vtt",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    plan_data = json.loads(res_json.stdout)
    assert plan_data["provider"] == "fake"
    assert plan_data["output_path"] is None
    assert plan_data["cache_hits"] == 0
    assert plan_data["cache_misses"] == 2
    assert plan_data["chapter_count"] == 1
    assert plan_data["transcript_formats"] == ["vtt"]
    assert len(plan_data["speakers"]) == 2
    assert len(plan_data["turns"]) == 2


def test_cli_generate_json_success_error_and_progress_modes(
    tmp_path: Path, monkeypatch: object
) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    runner = CliRunner()
    script = tmp_path / "ep.txt"
    script.write_text(
        "@chapter Intro\n"
        "Alex: Hello world from JSON mode with progress reporting.\n"
        "Ben: Checking clean separation between stdout and stderr.\n",
        encoding="utf-8",
    )

    # 1. --json + --progress jsonl: stdout is pure valid JSON; stderr has valid JSONL events.
    out_wav = tmp_path / "ep_json.wav"
    res_json_jsonl = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_wav),
            "--json",
            "--progress",
            "jsonl",
        ],
    )
    assert res_json_jsonl.exit_code == 0, res_json_jsonl.output
    assert out_wav.is_file()
    result_payload = json.loads(res_json_jsonl.stdout)
    assert result_payload["output_path"] == str(out_wav)
    assert result_payload["sample_rate"] == 24000
    assert result_payload["channels"] == 1
    assert len(result_payload["turns"]) == 2
    assert len(result_payload["chapters"]) == 1

    jsonl_lines = [
        line for line in res_json_jsonl.stderr.splitlines() if line.strip().startswith("{")
    ]
    assert len(jsonl_lines) >= 4
    events = [json.loads(line) for line in jsonl_lines]
    stages = {ev["stage"] for ev in events}
    assert {"validate", "synthesize", "mix", "export"}.issubset(stages)

    # 2. --json on PodgenError emits structured JSON error on stdout and exits 1.
    bad_script = tmp_path / "bad.txt"
    bad_script.write_text("Alex:   \n", encoding="utf-8")
    res_err = runner.invoke(
        cli,
        [
            "generate",
            str(bad_script),
            "--provider",
            "fake",
            "-o",
            str(tmp_path / "bad.wav"),
            "--json",
        ],
    )
    assert res_err.exit_code == 1
    err_payload = json.loads(res_err.stdout)
    assert err_payload["error"] is True
    assert err_payload["error_type"] == "ScriptParseError"
    assert err_payload["line"] == 1
    assert err_payload["path"] == str(bad_script)

    # 3. --progress lines emits [stage] (cur/total) to stderr without polluting stdout.
    out_lines = tmp_path / "ep_lines.wav"
    res_lines = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_lines),
            "--progress",
            "lines",
        ],
    )
    assert res_lines.exit_code == 0, res_lines.output
    assert "[synthesize]" in res_lines.stderr
    assert "[synthesize]" not in res_lines.stdout
    assert "Generated " in res_lines.stdout

    # 4. --progress bar renders progress on stderr without polluting stdout.
    out_bar = tmp_path / "ep_bar.wav"
    res_bar = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_bar),
            "--progress",
            "bar",
        ],
    )
    assert res_bar.exit_code == 0, res_bar.output
    assert "Synthesizing" in res_bar.stderr
    assert "[validate]" in res_bar.stderr
    assert "Generated " in res_bar.stdout

    # 5. --progress none emits no progress lines on stderr.
    out_none = tmp_path / "ep_none.wav"
    res_none = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_none),
            "--progress",
            "none",
        ],
    )
    assert res_none.exit_code == 0, res_none.output
    assert "[synthesize]" not in res_none.stderr
    assert "Synthesizing" not in res_none.stderr

    # 6. --progress auto selects 'bar' on TTY stderr and 'none' on non-TTY stderr.
    import podgen.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_stderr_is_tty", lambda: True)
    assert (
        cli_mod._resolve_progress_mode("auto", verbose=False, quiet=False, as_json=False) == "bar"
    )
    assert (
        cli_mod._resolve_progress_mode("auto", verbose=False, quiet=True, as_json=False) == "none"
    )
    assert (
        cli_mod._resolve_progress_mode("auto", verbose=False, quiet=False, as_json=True) == "none"
    )
    assert (
        cli_mod._resolve_progress_mode("auto", verbose=True, quiet=False, as_json=False) == "lines"
    )
    assert (
        cli_mod._resolve_progress_mode("jsonl", verbose=False, quiet=False, as_json=True) == "jsonl"
    )
    monkeypatch.setattr(cli_mod, "_stderr_is_tty", lambda: False)
    assert (
        cli_mod._resolve_progress_mode("auto", verbose=False, quiet=False, as_json=False) == "none"
    )


def test_cli_validate_json_and_voice_create_json(tmp_path: Path) -> None:
    runner = CliRunner()

    # podgen validate --json (valid with warning)
    warn_script = tmp_path / "warn.txt"
    warn_script.write_text("Alex: Hi [laughter].\n", encoding="utf-8")
    res_val = runner.invoke(cli, ["validate", str(warn_script), "--json"])
    assert res_val.exit_code == 0, res_val.output
    val_payload = json.loads(res_val.stdout)
    assert val_payload["valid"] is True
    assert val_payload["speakers"] == ["Alex"]
    assert val_payload["turn_count"] == 1
    assert any(i["code"] == "NONVERBAL_SHORT_TURN" for i in val_payload["issues"])

    # podgen validate --json --strict exits 1 while still outputting valid report JSON
    res_val_strict = runner.invoke(cli, ["validate", str(warn_script), "--json", "--strict"])
    assert res_val_strict.exit_code == 1
    assert json.loads(res_val_strict.stdout)["valid"] is True

    # podgen validate --json on parse failure emits structured JSON error on stdout
    missing_script = tmp_path / "does_not_exist.txt"
    res_val_err = runner.invoke(cli, ["validate", str(missing_script), "--json"])
    assert res_val_err.exit_code == 1
    val_err = json.loads(res_val_err.stdout)
    assert val_err["error"] is True
    assert val_err["error_type"] == "ScriptParseError"

    # podgen voice-create --json (success with audition)
    pt_out = tmp_path / "host.pt"
    aud_wav = tmp_path / "audition.wav"
    res_vc = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--preset",
            "host_male",
            "--seed",
            "7",
            "-o",
            str(pt_out),
            "--audition",
            str(aud_wav),
            "--json",
        ],
    )
    assert res_vc.exit_code == 0, res_vc.output
    vc_payload = json.loads(res_vc.stdout)
    assert vc_payload["output_path"] == str(pt_out)
    assert vc_payload["audition_path"] == str(aud_wav)
    assert vc_payload["mode"] == "design"
    assert isinstance(vc_payload["prompt_key"], str) and vc_payload["prompt_key"]

    # podgen voice-create --json (failure emits structured JSON error on stdout)
    res_vc_err = runner.invoke(
        cli,
        [
            "voice-create",
            "--provider",
            "fake",
            "--preset",
            "host_male",
            "--design",
            "male",
            "-o",
            str(pt_out),
            "--json",
        ],
    )
    assert res_vc_err.exit_code == 1
    vc_err = json.loads(res_vc_err.stdout)
    assert vc_err["error"] is True
    assert vc_err["error_type"] == "ConfigurationError"


def test_cli_qc_subcommand_pass_fail_json_and_missing_file(tmp_path: Path) -> None:
    runner = CliRunner()
    script = tmp_path / "ep.txt"
    script.write_text(
        "Alex: Generating a mono speech episode at broadcast loudness for QC inspection.\n"
        "Ben: Verifying both passing and failing broadcast QC profiles.\n",
        encoding="utf-8",
    )
    wav_path = tmp_path / "mono_ep.wav"
    gen_res = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(wav_path),
        ],
    )
    assert gen_res.exit_code == 0, gen_res.output
    assert wav_path.is_file()

    # 1. Passing profile (mono_speech targets -19 LUFS) -> exit 0, human-readable output.
    res_pass = runner.invoke(cli, ["qc", str(wav_path), "--profile", "mono_speech"])
    assert res_pass.exit_code == 0, res_pass.output
    assert "Audio QC Report:" in res_pass.stdout
    assert "[mono_speech] - PASS" in res_pass.stdout
    assert "[PASS] integrated_lufs:" in res_pass.stdout

    # 2. Failing profile (ebu_r128 targets -23 LUFS vs -19 LUFS) -> exit 1.
    res_fail = runner.invoke(cli, ["qc", str(wav_path), "--profile", "ebu_r128"])
    assert res_fail.exit_code == 1
    assert "[ebu_r128] - FAIL" in res_fail.stdout
    assert "[FAIL] integrated_lufs:" in res_fail.stdout

    # 3. --json output for pass and fail.
    res_json_pass = runner.invoke(cli, ["qc", str(wav_path), "--profile", "mono_speech", "--json"])
    assert res_json_pass.exit_code == 0, res_json_pass.output
    payload_pass = json.loads(res_json_pass.stdout)
    assert payload_pass["file"] == str(wav_path)
    assert payload_pass["profile"] == "mono_speech"
    assert payload_pass["passed"] is True
    assert isinstance(payload_pass["checks"], list) and len(payload_pass["checks"]) >= 4
    assert "integrated_lufs" in payload_pass["metrics"]

    res_json_fail = runner.invoke(cli, ["qc", str(wav_path), "--profile", "ebu_r128", "--json"])
    assert res_json_fail.exit_code == 1
    payload_fail = json.loads(res_json_fail.stdout)
    assert payload_fail["passed"] is False

    # 4. Missing file -> exit 1, structured JSON error under --json.
    missing_wav = tmp_path / "does_not_exist.wav"
    res_missing_json = runner.invoke(cli, ["qc", str(missing_wav), "--json"])
    assert res_missing_json.exit_code == 1
    err_payload = json.loads(res_missing_json.stdout)
    assert err_payload["error"] is True
    assert err_payload["error_type"] == "AudioProcessingError"

    res_missing_text = runner.invoke(cli, ["qc", str(missing_wav)])
    assert res_missing_text.exit_code == 1
    assert "Error:" in res_missing_text.stderr


def test_cli_generate_qc_flags_and_report(tmp_path: Path) -> None:
    runner = CliRunner()
    script = tmp_path / "ep_qc.txt"
    script.write_text(
        "Alex: Testing generate CLI with QC retry, profile, and JSON report export.\n"
        "Ben: Confirming clean summary lines and strict mode enforcement.\n",
        encoding="utf-8",
    )
    out_wav = tmp_path / "ep_qc.wav"
    qc_report_path = tmp_path / "qc.json"

    res = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_wav),
            "--qc-retry",
            "2",
            "--qc-profile",
            "mono_speech",
            "--qc-report",
            str(qc_report_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_wav.is_file()
    assert qc_report_path.is_file()
    assert "QC [mono_speech]: PASS" in res.stdout
    assert str(qc_report_path) in res.stdout

    report_data = json.loads(qc_report_path.read_text(encoding="utf-8"))
    assert report_data["profile"] == "mono_speech"
    assert report_data["passed"] is True

    # --json includes qc_report and qc_report_path cleanly without printing text lines to stdout.
    out_wav2 = tmp_path / "ep_qc_json.wav"
    qc_report_path2 = tmp_path / "qc2.json"
    res_json = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(out_wav2),
            "--qc-retry",
            "1",
            "--qc-profile",
            "mono_speech",
            "--qc-report",
            str(qc_report_path2),
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    gen_payload = json.loads(res_json.stdout)
    assert gen_payload["qc_report"]["profile"] == "mono_speech"
    assert gen_payload["qc_report"]["passed"] is True
    assert gen_payload["qc_report_path"] == str(qc_report_path2)

    # --qc-strict with mismatched profile exits 1.
    res_strict = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "-o",
            str(tmp_path / "strict_fail.wav"),
            "--qc-profile",
            "ebu_r128",
            "--qc-strict",
            "--json",
        ],
    )
    assert res_strict.exit_code == 1
    strict_err = json.loads(res_strict.stdout)
    assert strict_err["error"] is True
    assert strict_err["error_type"] == "AudioProcessingError"


def test_cli_schema_subcommand_stdout_and_file_export(tmp_path: Path) -> None:
    runner = CliRunner()

    for target in ("script", "voices", "result", "lexicon"):
        res = runner.invoke(cli, ["schema", target])
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.stdout)
        assert parsed["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert parsed["$id"].endswith(f"/{target}.schema.json")

    out_file = tmp_path / "schemas" / "script.schema.json"
    res_file = runner.invoke(cli, ["schema", "SCRIPT", "-o", str(out_file)])
    assert res_file.exit_code == 0, res_file.output
    assert out_file.is_file()
    assert "Exported script JSON Schema" in res_file.stdout
    disk_schema = json.loads(out_file.read_text(encoding="utf-8"))
    assert disk_schema["$id"].endswith("/script.schema.json")

    res_bad = runner.invoke(cli, ["schema", "unknown"])
    assert res_bad.exit_code == 2


def test_cli_validate_lexicon_and_preview_tts(tmp_path: Path) -> None:
    script = tmp_path / "ep.txt"
    script.write_text(
        "---\n"
        'title: "Lexicon Preview"\n'
        "pronunciations:\n"
        '  Kubernetes: "koo-ber-net-eez"\n'
        '  SQL: "sequel"\n'
        "---\n"
        "Alex: Hello everyone, welcome back to the show today.\n"
        "Ben: Today we deploy Kubernetes and query SQL cleanly.\n",
        encoding="utf-8",
    )
    lex_file = tmp_path / "lex.yaml"
    lex_file.write_text('SQL: "ess-cue-ell"\n', encoding="utf-8")

    runner = CliRunner()

    # Human-readable preview
    res_text = runner.invoke(
        cli,
        ["validate", str(script), "--lexicon", str(lex_file), "--preview-tts"],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "TTS Lexicon Previews (1 transformed turn(s)):" in res_text.stdout
    assert "koo-ber-net-eez" in res_text.stdout
    assert "ess-cue-ell" in res_text.stdout

    # JSON output includes tts_previews when --preview-tts is set
    res_json = runner.invoke(
        cli,
        ["validate", str(script), "--lexicon", str(lex_file), "--preview-tts", "--json"],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["valid"] is True
    assert len(payload["tts_previews"]) == 1
    preview = payload["tts_previews"][0]
    assert preview["turn_number"] == 2
    assert preview["speaker"] == "Ben"
    assert "Kubernetes" in preview["original_text"]
    assert "koo-ber-net-eez" in preview["tts_text"]
    assert "ess-cue-ell" in preview["tts_text"]

    # Without --preview-tts, JSON output does not add tts_previews
    res_plain_json = runner.invoke(cli, ["validate", str(script), "--json"])
    assert res_plain_json.exit_code == 0, res_plain_json.output
    assert "tts_previews" not in json.loads(res_plain_json.stdout)

    # Missing lexicon file returns exit code 1 with structured error
    res_missing = runner.invoke(
        cli,
        ["validate", str(script), "--lexicon", str(tmp_path / "nope.yaml"), "--json"],
    )
    assert res_missing.exit_code == 1
    err = json.loads(res_missing.stdout)
    assert err["error"] is True
    assert err["error_type"] == "ConfigurationError"


def test_cli_generate_turns_chapter_turn_seed_and_lexicon(tmp_path: Path) -> None:
    script = tmp_path / "ep_v21.txt"
    script.write_text(
        "@chapter Intro\n"
        "Alex: Welcome to our first chapter introducing Kubernetes basics today.\n"
        "Ben: Glad to be here for the opening discussion with Alex.\n"
        "@chapter Deep Dive\n"
        "Alex: Now let us dive deep into Kubernetes scheduling and storage.\n"
        "Ben: That sounds great, let us wrap up this chapter cleanly.\n",
        encoding="utf-8",
    )
    lex_file = tmp_path / "lex.json"
    lex_file.write_text(json.dumps({"Kubernetes": "koo-ber-net-eez"}), encoding="utf-8")
    cache_dir = tmp_path / ".podgen_cache"
    runner = CliRunner()

    # Dry-run with --turns 2-3 --turn-seed 3=77 --lexicon
    res_plan = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "--turns",
            "2-3",
            "--turn-seed",
            "3=77",
            "--lexicon",
            str(lex_file),
            "--dry-run",
            "--json",
        ],
    )
    assert res_plan.exit_code == 0, res_plan.output
    plan_payload = json.loads(res_plan.stdout)
    assert plan_payload["selected_turns"] == 2
    assert plan_payload["total_turns"] == 4
    assert plan_payload["slice_description"] == "turns 2-3"
    assert [t["turn_index"] for t in plan_payload["turns"]] == [1, 2]

    # Actual generate with --turns 3-4 --turn-seed 3=77 --lexicon + --transcript vtt
    out_wav = tmp_path / "slice.wav"
    res_gen = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "--turns",
            "3-4",
            "--turn-seed",
            "3=77",
            "--lexicon",
            str(lex_file),
            "--transcript",
            "vtt",
            "-o",
            str(out_wav),
            "--json",
        ],
    )
    assert res_gen.exit_code == 0, res_gen.output
    gen_payload = json.loads(res_gen.stdout)
    assert out_wav.is_file()
    assert [t["turn_index"] for t in gen_payload["turns"]] == [2, 3]
    vtt_text = Path(gen_payload["transcript_files"]["vtt"]).read_text(encoding="utf-8")
    assert "Kubernetes" in vtt_text
    assert "koo-ber-net-eez" not in vtt_text

    # --chapter "Deep Dive" hits cache for Turn 4 and synthesizes Turn 3 (since Turn 3 had seed=77 above)
    out_ch = tmp_path / "ch2.wav"
    res_ch = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "--chapter",
            "Deep Dive",
            "--lexicon",
            str(lex_file),
            "-o",
            str(out_ch),
            "--json",
        ],
    )
    assert res_ch.exit_code == 0, res_ch.output
    ch_payload = json.loads(res_ch.stdout)
    assert ch_payload["cache_hits"] == 1
    assert ch_payload["cache_misses"] == 1
    assert [c["title"] for c in ch_payload["chapters"]] == ["Deep Dive"]

    # Combining --turns and --chapter fails cleanly
    res_conflict = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--turns",
            "1-2",
            "--chapter",
            "Intro",
            "--dry-run",
            "--json",
        ],
    )
    assert res_conflict.exit_code == 1
    assert json.loads(res_conflict.stdout)["error_type"] == "ConfigurationError"

    # Malformed --turn-seed fails cleanly
    for bad_ts in ("bad", "0=42", "2=-1", "abc=1"):
        res_bad_ts = runner.invoke(
            cli,
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--turn-seed",
                bad_ts,
                "--dry-run",
                "--json",
            ],
        )
        assert res_bad_ts.exit_code == 1
        assert json.loads(res_bad_ts.stdout)["error_type"] == "ConfigurationError"


def _write_jobs_script(tmp_path: Path) -> Path:
    script = tmp_path / "jobs.txt"
    script.write_text(
        "Alex: First line for the parallel jobs flag test.\n"
        "Ben: Second line for the parallel jobs flag test.\n"
        "Alex: Third line for the parallel jobs flag test.\n"
        "Ben: Fourth line for the parallel jobs flag test.\n",
        encoding="utf-8",
    )
    return script


def _spy_resolved_jobs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    import podgen.pipeline as pipeline_mod

    seen: list[int] = []
    orig_resolve = pipeline_mod.resolve_config

    def _spy(*args: object, **kwargs: object) -> object:
        resolved = orig_resolve(*args, **kwargs)  # type: ignore[arg-type]
        seen.append(resolved.jobs)
        return resolved

    monkeypatch.setattr(pipeline_mod, "resolve_config", _spy)
    return seen


def test_cli_generate_jobs_flag_end_to_end_and_precedence_over_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PODGEN_JOBS", raising=False)
    script = _write_jobs_script(tmp_path)
    seen = _spy_resolved_jobs(monkeypatch)
    runner = CliRunner()

    def invoke(*extra: str, name: str) -> object:
        return runner.invoke(
            cli,
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--no-cache",
                "-o",
                str(tmp_path / f"{name}.wav"),
                *extra,
            ],
        )

    # Omitted flag, no env -> default 1.
    res = invoke(name="default")
    assert res.exit_code == 0, res.output  # type: ignore[attr-defined]
    assert seen[-1] == 1

    # Explicit flag is honored and produces valid audio with the concurrency-capable fake provider.
    res = invoke("--jobs", "4", name="flag")
    assert res.exit_code == 0, res.output  # type: ignore[attr-defined]
    assert seen[-1] == 4
    assert (tmp_path / "flag.wav").is_file()

    # Env is honored when the flag is omitted (omitted flag must not override env).
    monkeypatch.setenv("PODGEN_JOBS", "3")
    res = invoke(name="env")
    assert res.exit_code == 0, res.output  # type: ignore[attr-defined]
    assert seen[-1] == 3

    # Explicit CLI flag overrides env.
    res = invoke("--jobs", "2", name="override")
    assert res.exit_code == 0, res.output  # type: ignore[attr-defined]
    assert seen[-1] == 2
    res = invoke("--jobs", "1", name="override1")
    assert res.exit_code == 0, res.output  # type: ignore[attr-defined]
    assert seen[-1] == 1


@pytest.mark.parametrize("bad_value", ["0", "33", "-1", "abc", "1.5"])
def test_cli_generate_rejects_invalid_jobs_flag(tmp_path: Path, bad_value: str) -> None:
    script = _write_jobs_script(tmp_path)
    res = CliRunner().invoke(
        cli,
        ["generate", str(script), "--provider", "fake", "--jobs", bad_value, "-o", "x.wav"],
    )
    assert res.exit_code == 2
    assert "--jobs" in res.output
    assert not (tmp_path / "x.wav").exists()


@pytest.mark.parametrize("bad_env", ["0", "33", "abc"])
def test_cli_generate_invalid_podgen_jobs_env_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_env: str
) -> None:
    monkeypatch.setenv("PODGEN_JOBS", bad_env)
    script = _write_jobs_script(tmp_path)
    out_wav = tmp_path / "bad_env.wav"
    res = CliRunner().invoke(
        cli, ["generate", str(script), "--provider", "fake", "-o", str(out_wav)]
    )
    assert res.exit_code != 0
    assert "PODGEN_JOBS" in res.output
    assert not out_wav.exists()


def test_cli_generate_dry_run_accepts_jobs_and_does_not_synthesize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podgen import FakeTTSProvider

    monkeypatch.delenv("PODGEN_JOBS", raising=False)
    script = _write_jobs_script(tmp_path)

    def _forbid_synth(self: FakeTTSProvider, *args: object, **kwargs: object) -> object:
        raise AssertionError("Dry-run must not synthesize.")

    monkeypatch.setattr(FakeTTSProvider, "synthesize", _forbid_synth)
    res = CliRunner().invoke(
        cli,
        ["generate", str(script), "--provider", "fake", "--dry-run", "--json", "--jobs", "4"],
    )
    assert res.exit_code == 0, res.output
    plan = json.loads(res.stdout)
    assert plan["provider"] == "fake"
    assert len(plan["turns"]) == 4
    assert "jobs" not in plan

    bad = CliRunner().invoke(
        cli, ["generate", str(script), "--provider", "fake", "--dry-run", "--jobs", "0"]
    )
    assert bad.exit_code == 2


# ---------------------------------------------------------------------------
# podgen cache --prune
# ---------------------------------------------------------------------------


def _seed_cli_cache(cache_dir: Path) -> dict[str, tuple[Path, Path]]:
    """Seed turns (110 B each) and prompts (220 B each) with known last-use ages."""
    turns = cache_dir / "turns"
    prompts = cache_dir / "prompts"
    turns.mkdir(parents=True)
    prompts.mkdir(parents=True)
    now = time.time()
    entries = {
        "t_old": (turns / "t_old.wav", turns / "t_old.json", 100, 10, 40),
        "t_new": (turns / "t_new.wav", turns / "t_new.json", 100, 10, 1),
        "p_old": (prompts / "p_old.pt", prompts / "p_old.json", 200, 20, 60),
        "p_new": (prompts / "p_new.pt", prompts / "p_new.json", 200, 20, 2),
    }
    out: dict[str, tuple[Path, Path]] = {}
    for name, (data, meta, dsize, msize, age_days) in entries.items():
        data.write_bytes(b"d" * dsize)
        meta.write_bytes(b"m" * msize)
        for path in (data, meta):
            os.utime(path, (now - age_days * 86400, now - age_days * 86400))
        out[name] = (data, meta)
    return out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", 0),
        ("1048576", 1048576),
        ("500B", 500),
        ("1KB", 1000),
        ("1KiB", 1024),
        ("500MB", 500_000_000),
        ("500MiB", 500 * 1024**2),
        ("2GB", 2_000_000_000),
        ("1.5GiB", int(1.5 * 1024**3)),
        ("1.5gb", 1_500_000_000),
        ("1tb", 10**12),
        ("1TiB", 1024**4),
        ("10 mb", 10_000_000),
        ("  7 KiB ", 7168),
        ("0.5KB", 500),
        ("0.0001KB", 0),
    ],
)
def test_cache_max_size_parsing_valid(text: str, expected: int) -> None:
    from podgen.cli import _parse_size_bytes

    assert _parse_size_bytes(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "abc", "-5", "-1MB", "1.5", "5 XB", "5K", "5MBB", "MB", "1,5MB", "1e3", "1.MB", "5 5MB"],
)
def test_cache_max_size_parsing_invalid_exits_nonzero_without_traceback(
    tmp_path: Path, text: str
) -> None:
    from podgen.cli import _parse_size_bytes

    runner = CliRunner()
    cache_dir = tmp_path / ".podgen_cache"
    seeded = _seed_cli_cache(cache_dir)
    res = runner.invoke(
        cli, ["cache", "--cache-dir", str(cache_dir), "--prune", f"--max-size={text}"]
    )
    assert res.exit_code != 0
    assert "Traceback" not in res.output
    assert "--max-size" in res.output
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert all(p.exists() for pair in seeded.values() for p in pair)
    with pytest.raises(Exception, match="--max-size"):
        _parse_size_bytes(text)


def test_cli_cache_prune_flag_rule_errors(tmp_path: Path) -> None:
    runner = CliRunner()
    cache_dir = tmp_path / ".podgen_cache"
    seeded = _seed_cli_cache(cache_dir)
    base = ["cache", "--cache-dir", str(cache_dir)]

    bad_invocations = [
        ["--prune"],  # no budget
        ["--prune", "--dry-run"],  # still no budget
        ["--dry-run"],  # dry-run without prune
        ["--dry-run", "--max-size", "1MB"],
        ["--clear", "--prune", "--max-age-days", "1"],
        ["--max-size", "1MB"],  # budget without prune
        ["--max-age-days", "1"],
        ["--clear", "--max-size", "1MB"],
        ["--prune", "--max-age-days", "1", "--turns-only", "--prompts-only"],
        ["--turns-only"],
        ["--prompts-only", "--dry-run"],
        ["--prune", "--max-age-days", "0"],
        ["--prune", "--max-age-days", "-3"],
        ["--prune", "--max-age-days", "nan"],
    ]
    for extra in bad_invocations:
        res = runner.invoke(cli, [*base, *extra])
        assert res.exit_code != 0, extra
        assert "Traceback" not in res.output, extra
        assert all(p.exists() for pair in seeded.values() for p in pair), extra

    res_json = runner.invoke(cli, [*base, "--prune", "--json"])
    assert res_json.exit_code == 1
    assert "error" in json.loads(res_json.output)

    # --clear and --turns-only keep working; --turns-only now also accepted with --prune.
    res_ok = runner.invoke(
        cli, [*base, "--prune", "--turns-only", "--max-size", "1GB", "--dry-run", "--json"]
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert json.loads(res_ok.output)["removed_turn_entries"] == 0
    res_msg = runner.invoke(cli, [*base, "--turns-only"])
    assert "--prune" in res_msg.output


def test_cli_cache_prune_end_to_end_dry_run_then_real_human_and_json(tmp_path: Path) -> None:
    runner = CliRunner()
    cache_dir = tmp_path / ".podgen_cache"
    seeded = _seed_cli_cache(cache_dir)
    base = ["cache", "--cache-dir", str(cache_dir)]
    all_files = [p for pair in seeded.values() for p in pair]

    # Dry run, human output: clearly marked, nothing deleted.
    res_dry = runner.invoke(cli, [*base, "--prune", "--max-age-days", "30", "--dry-run"])
    assert res_dry.exit_code == 0, res_dry.output
    assert "Dry run" in res_dry.output
    assert "would prune 1 turn(s), 1 prompt(s)" in res_dry.output
    assert "Nothing was removed" in res_dry.output
    assert all(p.exists() for p in all_files)

    # Dry run, JSON output: result fields plus cache_dir.
    res_dry_json = runner.invoke(
        cli, [*base, "--prune", "--max-age-days", "30", "--dry-run", "--json"]
    )
    assert res_dry_json.exit_code == 0, res_dry_json.output
    dry_payload = json.loads(res_dry_json.output)
    assert dry_payload == {
        "cache_dir": str(cache_dir),
        "dry_run": True,
        "removed_turn_entries": 1,
        "removed_prompt_entries": 1,
        "removed_orphan_files": 0,
        "removed_tmp_files": 0,
        "removed_bytes": 330,
        "remaining_turn_entries": 1,
        "remaining_prompt_entries": 1,
        "remaining_bytes": 330,
    }
    assert all(p.exists() for p in all_files)

    # Real run with the same budget removes exactly the dry-run set.
    res_real = runner.invoke(cli, [*base, "--prune", "--max-age-days", "30", "--json"])
    assert res_real.exit_code == 0, res_real.output
    real_payload = json.loads(res_real.output)
    assert real_payload == {**dry_payload, "dry_run": False}
    assert not any(p.exists() for p in (*seeded["t_old"], *seeded["p_old"]))
    assert all(p.exists() for p in (*seeded["t_new"], *seeded["p_new"]))

    res_info = runner.invoke(cli, [*base, "--json"])
    info = json.loads(res_info.output)
    assert info["turn_entries"] == real_payload["remaining_turn_entries"]
    assert info["prompt_entries"] == real_payload["remaining_prompt_entries"]
    assert info["total_bytes"] == real_payload["remaining_bytes"]

    # Size budget, human output, prompts-only: 220 B prompt budget already met -> no-op;
    # turns-only 0 B budget evicts the remaining turn.
    res_noop = runner.invoke(cli, [*base, "--prune", "--max-size", "220B", "--prompts-only"])
    assert res_noop.exit_code == 0, res_noop.output
    assert res_noop.output.startswith("Pruned 0 turn(s), 0 prompt(s)")
    assert "Dry run" not in res_noop.output
    res_turns = runner.invoke(cli, [*base, "--prune", "--max-size", "0", "--turns-only"])
    assert res_turns.exit_code == 0, res_turns.output
    assert res_turns.output.startswith("Pruned 1 turn(s), 0 prompt(s)")
    assert not any(p.exists() for p in seeded["t_new"])
    assert all(p.exists() for p in seeded["p_new"])


def test_cli_cache_prune_nonexistent_dir_is_clean_zero(tmp_path: Path) -> None:
    runner = CliRunner()
    cache_dir = tmp_path / "nope"
    res = runner.invoke(
        cli, ["cache", "--cache-dir", str(cache_dir), "--prune", "--max-size", "1MB", "--json"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["removed_bytes"] == 0 and payload["remaining_bytes"] == 0
    assert not cache_dir.exists()
