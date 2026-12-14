"""Unit tests for PodGen v2.0 Click CLI, precedence, bounds, and import purity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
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
    assert proc_api.stdout.strip() == __version__

    # 2. `podgen validate` and `podgen voices` never import torch or omnivoice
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
