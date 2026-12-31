"""Tier 1: Opaque-box happy-path feature E2E tests (55 tests across A1-A10)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.e2e.conftest import (
    estimate_dominant_f0_hz,
    estimate_ducking_delta_db,
    find_active_band_bounds_s,
    independent_lufs,
    independent_true_peak_dbtp,
    measure_band_rms_db,
    probe_ffprobe,
    read_audio_file,
    write_music_bed_wav,
    write_ref_voice_wav,
    write_script,
    write_sfx_wav,
    write_yaml,
)


def _make_fake_omnivoice_model(
    *,
    f0_hz: float = 155.0,
    record_calls: list[dict[str, Any]] | None = None,
    record_prompts: list[dict[str, Any]] | None = None,
) -> Any:
    """Build a pure-Python test double conforming to OmniVoiceModelProtocol."""

    class _FakePrompt:
        def __init__(self, speaker_tag: str) -> None:
            self.speaker_tag = speaker_tag

        def save(self, path: Path | str) -> None:
            Path(path).write_text(
                json.dumps({"fake_omnivoice_prompt": self.speaker_tag}),
                encoding="utf-8",
            )

        @classmethod
        def load(cls, path: Path | str) -> _FakePrompt:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls(str(data.get("fake_omnivoice_prompt", "loaded")))

    class _FakeOmniVoiceModel:
        sampling_rate = 24000
        device = "cpu"

        def supported_language_ids(self) -> set[str]:
            return {"en", "es", "zh", "fr", "de", "ja"}

        def supported_language_names(self) -> set[str]:
            return {"english", "spanish", "chinese", "french", "german", "japanese"}

        def create_voice_clone_prompt(
            self,
            ref_audio: Any,
            ref_text: str | None = None,
            preprocess_prompt: bool = True,
        ) -> _FakePrompt:
            if record_prompts is not None:
                record_prompts.append(
                    {
                        "ref_audio": ref_audio,
                        "ref_text": ref_text,
                        "preprocess_prompt": preprocess_prompt,
                    }
                )
            return _FakePrompt(str(ref_text or "cloned"))

        def generate(self, text: str | list[str], **kwargs: Any) -> list[np.ndarray]:
            if record_calls is not None:
                record_calls.append({"text": text, **kwargs})
            text_str = text[0] if isinstance(text, list) else str(text)
            words = max(1, len(text_str.split()))
            speed = float(kwargs.get("speed") or 1.0)
            dur_s = max(0.45, min(6.0, (words * 0.28) / max(speed, 0.25)))
            n = round(dur_s * self.sampling_rate)
            t = np.arange(n, dtype=np.float64) / float(self.sampling_rate)
            phase = 2.0 * np.pi * f0_hz * t
            sig = (0.55 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)) * (
                0.55 + 0.45 * np.sin(2.0 * np.pi * 4.0 * t)
            )
            rms = float(np.sqrt(np.mean(sig**2)))
            if rms > 0.0:
                sig *= (10.0 ** (-20.0 / 20.0)) / rms
            return [np.clip(sig, -0.95, 0.95).astype(np.float32)]

    return _FakeOmniVoiceModel()


# ===========================================================================
# A1: Packaging, CLI Entrypoint, example_script.txt & Public API Hygiene (5)
# ===========================================================================


def test_a1_cli_version(run_podgen) -> None:
    res = run_podgen(["--version"]).assert_ok()
    assert "2.1.0" in res.stdout


def test_a1_cli_help_lists_subcommands(run_podgen) -> None:
    res = run_podgen(["--help"]).assert_ok()
    for subcmd in ("generate", "validate", "voices", "voice-create", "schema"):
        assert subcmd in res.stdout


def test_a1_public_api_import_hygiene(run_python, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("PODGEN_PROVIDER=fake\nPODGEN_SPEED=1.75\n", encoding="utf-8")
    code = """
import logging, os, sys
before_env = dict(os.environ)
import podgen
assert podgen.__version__ == "2.1.0"
assert dict(os.environ) == before_env
for forbidden in ("torch", "omnivoice", "click", "pydub", "mutagen"):
    assert forbidden not in sys.modules, f"Unexpected eager import: {forbidden}"
handlers = logging.getLogger("podgen").handlers
assert any(isinstance(h, logging.NullHandler) for h in handlers)
print("OK")
"""
    res = run_python(code, cwd=tmp_path).assert_ok()
    assert res.stdout.strip() == "OK"
    assert res.stderr == ""


def test_a1_example_script_validates_and_generates(run_podgen, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    example_copy = tmp_path / "example_script.txt"
    shutil.copy2(repo_root / "example_script.txt", example_copy)

    val_res = run_podgen(["validate", str(example_copy)]).assert_ok()
    assert "Alex" in val_res.combined and "Ben" in val_res.combined

    out_wav = tmp_path / "example.wav"
    run_podgen(
        ["generate", str(example_copy), "--provider", "fake", "-o", str(out_wav)],
        timeout=90.0,
    ).assert_ok()
    info = read_audio_file(out_wav)
    assert info.sample_rate == 24000
    assert info.channels == 1
    assert info.duration_s > 5.0
    lufs = independent_lufs(info.samples, info.sample_rate)
    peak = independent_true_peak_dbtp(info.samples)
    assert abs(lufs - (-19.0)) <= 0.8
    assert peak <= -1.0


def test_a1_python_api_end_to_end_fake_provider(tmp_path: Path) -> None:
    import podgen

    script = write_script(
        tmp_path,
        "api.txt",
        (
            "Episode Title: Python API Episode\n\n"
            "@chapter Opening\n"
            "Alex: Hello from the Python public API test with enough words to sound natural.\n"
            "Ben: Glad to verify the pipeline result and progress callback cleanly.\n"
        ),
    )
    out_wav = tmp_path / "api_out.wav"
    events: list[Any] = []
    cfg = podgen.PipelineConfig(
        output_path=out_wav,
        provider="fake",
        on_error="fail",
        no_cache=True,
    )
    provider = podgen.FakeTTSProvider()
    pipeline = podgen.PodcastPipeline(
        config=cfg,
        provider=provider,
        progress_callback=events.append,
    )
    result = pipeline.run(script)

    assert isinstance(result, podgen.PipelineResult)
    assert result.output_path == out_wav
    assert out_wav.is_file()
    assert result.sample_rate == 24000
    assert result.channels == 1
    assert result.duration_s > 1.0
    assert result.errors == ()
    assert len(events) >= 1
    assert any(ev.stage in {"validate", "synthesize", "master", "export"} for ev in events)


# ===========================================================================
# A2: Multi-Format Script Parsing (.txt/.md+FM/.yaml/.json) & Validation (6)
# ===========================================================================


def test_a2_plain_txt_headers_comments_and_multiline(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "plain.txt",
        (
            "Episode Title: Plain Text Features\n"
            "Show: Engineering Hour\n"
            "Author: Dr. Jane Smith\n"
            "# Full-line comment inside header zone\n"
            "\n"
            "Dr. Jane Smith: Welcome to Engineering Hour.\n"
            "  Indented continuation stays attached to Jane.\n"
            "Key detail: unindented prose with a colon also stays attached.\n"
            "\n"
            "# Comment between turns\n"
            "José García: Hola everyone, happy to join this deep dive today.\n"
        ),
    )
    val_res = run_podgen(["validate", str(script)]).assert_ok()
    assert "Dr. Jane Smith" in val_res.combined
    assert "José García" in val_res.combined

    out_wav = tmp_path / "plain.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    info = read_audio_file(out_wav)
    assert info.duration_s > 2.0
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8


def test_a2_markdown_yaml_frontmatter(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "episode.md",
        (
            "---\n"
            'title: "Markdown Episode"\n'
            'show: "PodGen Weekly"\n'
            'author: "Alex"\n'
            "target_lufs: -17.0\n"
            "speed: 1.1\n"
            "pause_scale: 0.8\n"
            "voices:\n"
            "  Alex:\n"
            "    mode: design\n"
            "    preset: host_male\n"
            "---\n"
            "@chapter Start\n"
            "Alex: This Markdown script uses YAML frontmatter for loudness and voice settings.\n"
        ),
    )
    run_podgen(["validate", str(script)]).assert_ok()
    out_wav = tmp_path / "md.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    info = read_audio_file(out_wav)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-17.0)) <= 0.8


def test_a2_yaml_script_generation(run_podgen, tmp_path: Path) -> None:
    sfx = write_sfx_wav(tmp_path / "chime.wav")
    script = write_yaml(
        tmp_path,
        "episode.yaml",
        {
            "metadata": {
                "title": "YAML Script",
                "show": "Structured Show",
                "author": "Alex",
            },
            "voices": {
                "Alex": {"mode": "design", "preset": "host_male"},
                "Ben": {"mode": "design", "preset": "cohost_female"},
            },
            "items": [
                {"type": "chapter", "title": "Opening"},
                {"type": "turn", "speaker": "Alex", "text": "Hello from structured YAML."},
                {"type": "pause", "duration_s": 0.4},
                {"type": "sfx", "path": sfx.name, "gain_db": -6.0, "mode": "insert"},
                {"type": "turn", "speaker": "Ben", "text": "Great to hear the chime."},
            ],
        },
    )
    run_podgen(["validate", str(script)]).assert_ok()
    out_wav = tmp_path / "yaml.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    info = read_audio_file(out_wav)
    assert info.channels == 2
    assert info.sample_rate == 44100


def test_a2_json_script_generation(run_podgen, tmp_path: Path) -> None:
    payload = {
        "metadata": {"title": "JSON Script", "target_lufs": -18.0},
        "voices": {"Alex": "host_male"},
        "items": [
            {"type": "chapter", "title": "JSON Part"},
            {"type": "turn", "speaker": "Alex", "text": "Direct JSON input generates audio."},
        ],
    }
    script = write_script(tmp_path, "episode.json", json.dumps(payload))
    run_podgen(["validate", str(script)]).assert_ok()
    out_wav = tmp_path / "json_out.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    info = read_audio_file(out_wav)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-18.0)) <= 0.8


def test_a2_validate_export_json_without_out(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "src.txt",
        (
            "Episode Title: Export Check\n\n"
            "@chapter One\n"
            "@speed 1.2\n"
            "Alex: Exporting AST to JSON without generating audio.\n"
        ),
    )
    exported = tmp_path / "ast.json"
    run_podgen(["validate", str(script), "--export-json", str(exported)]).assert_ok()
    data = json.loads(exported.read_text(encoding="utf-8"))
    assert data["metadata"]["title"] == "Export Check"
    assert any(item["type"] == "chapter" and item["title"] == "One" for item in data["items"])
    turn = next(item for item in data["items"] if item["type"] == "turn")
    assert turn["speed"] == pytest.approx(1.2)


def test_a2_validate_cli_reports_speakers_turns_chapters(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "report.txt",
        ("@chapter First\nAlex: Turn one.\nBen: Turn two.\n@chapter Second\nAlex: Turn three.\n"),
    )
    res = run_podgen(["validate", str(script)]).assert_ok()
    assert "Alex" in res.combined and "Ben" in res.combined
    assert "3" in res.combined
    assert "2" in res.combined


# ===========================================================================
# A3: Directives & Timing (@chapter/Segment, @pause, @speed, @lang, tags) (6)
# ===========================================================================


@pytest.mark.ffmpeg
def test_a3_chapter_and_legacy_segment_markers(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "chapters.txt",
        (
            "Episode Title: Chapter Formats\n\n"
            "@chapter Modern Chapter\n"
            "Alex: Starting the modern chapter directive section cleanly.\n\n"
            "Segment 2: Legacy Segment\n"
            "Ben: Continuing with the legacy segment marker format.\n"
        ),
    )
    out_mp3 = tmp_path / "chapters.mp3"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_mp3)]).assert_ok()
    probe = probe_ffprobe(out_mp3)
    assert len(probe.chapters) == 2
    assert probe.chapters[0].title == "Modern Chapter"
    assert probe.chapters[1].title == "Legacy Segment"
    assert probe.chapters[0].start_s < probe.chapters[1].start_s < probe.chapters[1].end_s


def test_a3_pause_directive_seconds_and_ms_unscaled(run_podgen, tmp_path: Path) -> None:
    base_script = write_script(
        tmp_path,
        "base.txt",
        "Alex: First line of dialogue.\nBen: Second line of dialogue.\n",
    )
    paused_script = write_script(
        tmp_path,
        "paused.txt",
        (
            "Alex: First line of dialogue.\n"
            "@pause 1.5s\n"
            "@pause 500ms\n"
            "Ben: Second line of dialogue.\n"
        ),
    )
    base_wav = tmp_path / "base.wav"
    paused_wav = tmp_path / "paused.wav"
    run_podgen(
        [
            "generate",
            str(base_script),
            "--provider",
            "fake",
            "--pause-scale",
            "0.0",
            "-o",
            str(base_wav),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(paused_script),
            "--provider",
            "fake",
            "--pause-scale",
            "0.0",
            "-o",
            str(paused_wav),
        ]
    ).assert_ok()
    delta = read_audio_file(paused_wav).duration_s - read_audio_file(base_wav).duration_s
    assert abs(delta - 2.0) <= 0.15


def test_a3_pause_scale_affects_inter_turn_gaps(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "gaps.txt",
        "Alex: One.\nBen: Two.\nAlex: Three.\n",
    )
    wav_0 = tmp_path / "p0.wav"
    wav_2 = tmp_path / "p2.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--pause-scale", "0.0", "-o", str(wav_0)]
    ).assert_ok()
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--pause-scale", "2.0", "-o", str(wav_2)]
    ).assert_ok()
    # 2 speaker changes * 0.8s * 2.0 = 3.2s extra gap
    delta = read_audio_file(wav_2).duration_s - read_audio_file(wav_0).duration_s
    assert delta >= 2.8


def test_a3_speed_directive_sticky_and_reset(run_podgen, tmp_path: Path) -> None:
    line = "This sentence has enough words to measure synthesized duration accurately."
    s_norm = write_script(tmp_path, "norm.txt", f"Alex: {line}\n")
    s_fast = write_script(tmp_path, "fast.txt", f"@speed 1.6\nAlex: {line}\n")
    s_reset = write_script(tmp_path, "reset.txt", f"@speed 1.6\n@speed reset\nAlex: {line}\n")

    w_norm = tmp_path / "norm.wav"
    w_fast = tmp_path / "fast.wav"
    w_reset = tmp_path / "reset.wav"
    for scr, out in ((s_norm, w_norm), (s_fast, w_fast), (s_reset, w_reset)):
        run_podgen(["generate", str(scr), "--provider", "fake", "-o", str(out)]).assert_ok()

    d_norm = read_audio_file(w_norm).duration_s
    d_fast = read_audio_file(w_fast).duration_s
    d_reset = read_audio_file(w_reset).duration_s
    assert d_fast < d_norm * 0.80
    assert abs(d_reset - d_norm) <= 0.15


def test_a3_lang_directive_sticky_and_reset(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "lang.txt",
        (
            "Alex: Opening in default English.\n"
            "@lang es\n"
            "Alex: Bienvenidos al programa de hoy.\n"
            "@lang reset\n"
            "Alex: Back to default language now.\n"
        ),
    )
    run_podgen(["validate", str(script), "--strict"]).assert_ok()
    out_wav = tmp_path / "lang.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    assert read_audio_file(out_wav).duration_s > 2.0


def test_a3_inline_nonverbal_and_cmu_tags_preserved(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "tags.txt",
        (
            "Alex: We should definitely laugh about that [laughter] right now during the show.\n"
            "Ben: Let us check pronunciation of [B EY1 S] inside a normal sentence.\n"
        ),
    )
    run_podgen(["validate", str(script), "--strict"]).assert_ok()
    out_wav = tmp_path / "tags.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    assert read_audio_file(out_wav).duration_s > 1.5


# ===========================================================================
# A4: Voice Modes, Closed Vocab, 17 Presets & voice-create (6)
# ===========================================================================


def test_a4_voices_command_lists_providers_17_presets_and_6_categories(run_podgen) -> None:
    res = run_podgen(["voices", "--json"]).assert_ok()
    data = json.loads(res.stdout)
    serialized = json.dumps(data).lower()
    assert "omnivoice" in serialized
    assert "fake" in serialized

    presets = data.get("presets", data)
    assert isinstance(presets, (dict, list))
    assert len(presets) == 17

    for preset_name in (
        "host_male",
        "cohost_female",
        "neutral_male_1",
        "whisper_female",
        "zh_male",
    ):
        assert preset_name in serialized
    for cat in ("gender", "age", "pitch", "style", "accent", "dialect"):
        assert cat in serialized


def test_a4_voice_auto_and_preset_modes(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "voices.txt",
        "Alex: Hello world from Alex.\nBen: Hello world from Ben.\n",
    )
    w_a = tmp_path / "a.wav"
    w_b = tmp_path / "b.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            "Alex=auto",
            "--voice",
            "Ben=preset:deep_male",
            "-o",
            str(w_a),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            "Alex=host_male",
            "--voice",
            "Ben=elder_narrator",
            "-o",
            str(w_b),
        ]
    ).assert_ok()
    assert read_audio_file(w_a).duration_s > 1.0
    assert read_audio_file(w_b).duration_s > 1.0


def test_a4_voice_design_mode_en_and_zh(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "design.txt",
        (
            "Alex: Testing closed vocabulary English design attributes.\n"
            "@lang zh\n"
            "Mei: 测试中文音色设计属性。\n"
        ),
    )
    out_wav = tmp_path / "design.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            "Alex=design:male, middle-aged, low pitch, british accent",
            "--voice",
            "Mei=design:女\uff0c青年\uff0c中音调",
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    assert read_audio_file(out_wav).duration_s > 1.0


def test_a4_voice_clone_mode_with_and_without_ref_text(run_podgen, tmp_path: Path) -> None:
    ref1 = write_ref_voice_wav(tmp_path / "ref1.wav", f0_hz=145.0)
    ref2 = write_ref_voice_wav(tmp_path / "ref2.wav", f0_hz=210.0)
    script = write_script(
        tmp_path,
        "clone.txt",
        "Alex: Cloned speaker one speaking.\nBen: Cloned speaker two speaking.\n",
    )
    out_wav = tmp_path / "clone.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            f"Alex=clone:{ref1}|ref_text=Sample reference text",
            "--voice",
            f"Ben=clone:{ref2}",
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    assert read_audio_file(out_wav).duration_s > 1.0


def test_a4_voices_yaml_cast_file_with_relative_paths(run_podgen, tmp_path: Path) -> None:
    ref = write_ref_voice_wav(tmp_path / "refs" / "alex.wav", f0_hz=140.0)
    assert ref.is_file()
    cast = write_yaml(
        tmp_path,
        "cast/cast.yaml",
        {
            "Alex": {"mode": "clone", "ref_audio": "../refs/alex.wav", "ref_text": "Ref text"},
            "Ben": {"mode": "design", "preset": "cohost_female"},
        },
    )
    script = write_script(
        tmp_path,
        "show.txt",
        "Alex: Speaking with relative ref audio in cast YAML.\nBen: Replying as cohost.\n",
    )
    out_wav = tmp_path / "cast_out.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--voices", str(cast), "-o", str(out_wav)]
    ).assert_ok()
    assert read_audio_file(out_wav).duration_s > 1.0


def test_a4_voice_create_and_profile_reuse(run_podgen, tmp_path: Path) -> None:
    ref = write_ref_voice_wav(tmp_path / "ref.wav", f0_hz=150.0)
    profile_pt = tmp_path / "alex.pt"
    audition_wav = tmp_path / "audition.wav"

    run_podgen(
        [
            "voice-create",
            "--provider",
            "fake",
            "--ref-audio",
            str(ref),
            "--ref-text",
            "Sample reference transcript",
            "-o",
            str(profile_pt),
            "--audition",
            str(audition_wav),
        ]
    ).assert_ok()
    assert profile_pt.is_file()
    assert audition_wav.is_file()
    assert read_audio_file(audition_wav).duration_s > 0.3

    script = write_script(tmp_path, "use_prof.txt", "Alex: Reusing saved voice profile.\n")
    out_wav = tmp_path / "reused.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            f"Alex=profile:{profile_pt}",
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    assert read_audio_file(out_wav).duration_s > 0.5


# ===========================================================================
# A5: OmniVoice Defensive Guards, Diagnostics, denoise & tn/fake-.pt (5)
# ===========================================================================


def test_a5_omnivoice_di_inference_mode_and_mitigations(tmp_path: Path) -> None:
    import podgen

    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_calls=calls, record_prompts=prompts)
    provider = podgen.OmniVoiceProvider(model=model)

    script = write_script(
        tmp_path,
        "omni_di.txt",
        (
            "Alex: Welcome everyone to a clean first turn that has plenty of words for anchoring.\n"
            "Alex: Here is the second turn by the same speaker reusing the locked voice.\n"
        ),
    )
    out_wav = tmp_path / "omni_di.wav"
    cfg = podgen.PipelineConfig(
        output_path=out_wav,
        voices={"Alex": podgen.VoiceProfile(mode="design", preset="host_male")},
        no_cache=True,
    )
    res = podgen.PodcastPipeline(config=cfg, provider=provider).run(script)

    assert res.output_path == out_wav and out_wav.is_file()
    assert len(prompts) == 1
    assert len(calls) >= 2
    assert calls[1].get("voice_clone_prompt") is not None
    for call in calls:
        assert call.get("pad_duration") == 0.0
        assert isinstance(call.get("speed"), float)


def test_a5_omnivoice_di_clone_ref_audio_trailing_pad_and_denoise(tmp_path: Path) -> None:
    import podgen

    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_calls=calls, record_prompts=prompts)
    provider = podgen.OmniVoiceProvider(model=model)

    ref_wav = write_ref_voice_wav(
        tmp_path / "ref.wav", duration_s=2.0, sample_rate=44100, channels=2
    )
    script = write_script(tmp_path, "clone_di.txt", "Alex: Cloned turn one.\n")

    for denoise_val in (True, False):
        calls.clear()
        prompts.clear()
        cfg = podgen.PipelineConfig(
            output_path=tmp_path / f"clone_{denoise_val}.wav",
            voices={
                "Alex": podgen.VoiceProfile(
                    mode="clone",
                    ref_audio=ref_wav,
                    ref_text="Reference text",
                    denoise=denoise_val,
                )
            },
            no_cache=True,
        )
        podgen.PodcastPipeline(config=cfg, provider=provider).run(script)
        assert len(prompts) == 1
        ref_arg = prompts[0]["ref_audio"]
        assert isinstance(ref_arg, tuple)
        arr, sr = ref_arg
        assert sr == 24000
        # 2.0s at 24 kHz = 48000 samples + 4800 trailing zero samples (200 ms)
        assert len(arr) == 48000 + 4800
        assert np.all(arr[-4800:] == 0.0)
        assert calls[0].get("denoise") is denoise_val


def test_a5_omnivoice_di_long_unpunctuated_chunking(tmp_path: Path) -> None:
    import podgen

    calls: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_calls=calls)
    provider = podgen.OmniVoiceProvider(model=model)

    long_words = ["word"] * 85
    long_words[40] = "[laughter]"
    script = write_script(tmp_path, "long_runon.txt", f"Alex: {' '.join(long_words)}\n")

    out_wav = tmp_path / "chunked.wav"
    cfg = podgen.PipelineConfig(
        output_path=out_wav,
        voices={"Alex": podgen.VoiceProfile(mode="design", preset="host_male")},
        no_cache=True,
    )
    podgen.PodcastPipeline(config=cfg, provider=provider).run(script)
    assert len(calls) >= 2
    assert any("[laughter]" in str(c["text"]) for c in calls)
    info = read_audio_file(out_wav)
    assert np.all(np.isfinite(info.samples))


def test_a5_validate_strict_passes_clean_and_notes_locked_leading_cmu(
    run_podgen, tmp_path: Path
) -> None:
    script = write_script(
        tmp_path,
        "cmu_locked.txt",
        "Alex: [B EY1 S] ball is a fun sport with plenty of strategy and excitement.\n",
    )
    res = run_podgen(["validate", str(script), "--strict"]).assert_ok()
    assert "Alex" in res.combined
    assert "1" in res.combined
    assert "LEADING_CMU_BRACKET" in res.combined
    assert "Anchor-and-Clone" in res.combined


def test_a5_omnivoice_di_lang_switch_adapts_accent(tmp_path: Path) -> None:
    import podgen

    calls: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_calls=calls)
    provider = podgen.OmniVoiceProvider(model=model)

    script = write_script(
        tmp_path,
        "lang_adapt.txt",
        (
            "Alex: First turn in English with plenty of clean words to establish the anchor voice.\n"
            "@lang es\n"
            "Alex: Ahora cambiamos al español en el segundo turno del episodio.\n"
        ),
    )
    cfg = podgen.PipelineConfig(
        output_path=tmp_path / "lang_adapt.wav",
        voices={"Alex": podgen.VoiceProfile(mode="design", preset="host_male")},
        no_cache=True,
    )
    podgen.PodcastPipeline(config=cfg, provider=provider).run(script)
    assert len(calls) >= 2
    es_call = calls[-1]
    assert es_call.get("voice_clone_prompt") is not None
    instruct = str(es_call.get("instruct") or "").lower()
    assert "american accent" not in instruct


# ===========================================================================
# A6: Audio Geometry, Pitch-Preserving Speed & Determinism (5)
# ===========================================================================


def test_a6_auto_geometry_speech_only_24k_mono(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "speech.txt", "Alex: Speech only episode.\n")
    out_wav = tmp_path / "speech.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    info = read_audio_file(out_wav)
    assert info.sample_rate == 24000
    assert info.channels == 1


def test_a6_auto_geometry_with_48k_stereo_music(run_podgen, tmp_path: Path) -> None:
    bg = write_music_bed_wav(tmp_path / "bg48.wav", duration_s=4.0, sample_rate=48000, channels=2)
    script = write_script(tmp_path, "music48.txt", "Alex: Episode with 48 kHz stereo music.\n")
    out_wav = tmp_path / "music48_out.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--background-music",
            str(bg),
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    info = read_audio_file(out_wav)
    assert info.sample_rate == 48000
    assert info.channels == 2


def test_a6_explicit_sample_rate_and_channels_override(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "override.txt", "Alex: Forced stereo 44.1 kHz.\n")
    out_wav = tmp_path / "override.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--sample-rate",
            "44100",
            "--channels",
            "stereo",
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    info = read_audio_file(out_wav)
    assert info.sample_rate == 44100
    assert info.channels == 2


def test_a6_speed_preserves_pitch_native_and_wsola_fallback(run_podgen, tmp_path: Path) -> None:
    import podgen

    script = write_script(
        tmp_path,
        "pitch.txt",
        "Alex: Measuring fundamental pitch stability across speech speed adjustments today.\n",
    )
    w1 = tmp_path / "s1.wav"
    w2 = tmp_path / "s15.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--speed", "1.0", "-o", str(w1)]
    ).assert_ok()
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--speed", "1.5", "-o", str(w2)]
    ).assert_ok()
    i1, i2 = read_audio_file(w1), read_audio_file(w2)
    assert i2.duration_s < i1.duration_s * 0.85
    f0_1 = estimate_dominant_f0_hz(i1.samples, i1.sample_rate)
    f0_2 = estimate_dominant_f0_hz(i2.samples, i2.sample_rate)
    assert f0_1 > 90.0
    assert abs(f0_2 - f0_1) / f0_1 <= 0.05

    # Part B: non-native speed provider exercising atempo/WSOLA fallback via Python API
    ref_wav = write_ref_voice_wav(tmp_path / "const_f0.wav", duration_s=2.4, f0_hz=155.0)
    ref_info = read_audio_file(ref_wav)

    class _NonNativeSpeedProvider:
        name = "non_native_test"
        supports_native_speed = False
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="fixed",
                mode=profile.mode,
                payload="fixed",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            return podgen.SynthesizedAudio(
                samples=ref_info.samples[:, 0].copy(),
                sample_rate=24000,
            )

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("fixed", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    wsola_out = tmp_path / "wsola.wav"
    cfg = podgen.PipelineConfig(
        output_path=wsola_out,
        speed=1.4,
        no_cache=True,
    )
    podgen.PodcastPipeline(config=cfg, provider=_NonNativeSpeedProvider()).run(script)
    w_info = read_audio_file(wsola_out)
    assert w_info.duration_s < 2.0
    f0_w = estimate_dominant_f0_hz(w_info.samples, w_info.sample_rate)
    assert abs(f0_w - 155.0) / 155.0 <= 0.05


def test_a6_seed_determinism(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "det.txt",
        "Alex: Deterministic synthesis output check.\nBen: Second turn check.\n",
    )
    w1 = tmp_path / "det1.wav"
    w2 = tmp_path / "det2.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--seed", "42", "--no-cache", "-o", str(w1)]
    ).assert_ok()
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--seed", "42", "--no-cache", "-o", str(w2)]
    ).assert_ok()
    a1 = read_audio_file(w1).samples
    a2 = read_audio_file(w2).samples
    assert a1.shape == a2.shape
    assert np.allclose(a1, a2, atol=1e-5)


# ===========================================================================
# A7: Broadcast Mastering, ITU-R BS.1770-4 Loudness & -1.0 dBTP Limiter (5)
# ===========================================================================


def test_a7_default_mono_lufs_minus_19_and_limiter(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "mono.txt",
        "Alex: Testing default mono loudness mastering target.\nBen: Confirming peak ceiling.\n",
    )
    out = tmp_path / "mono.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out)]).assert_ok()
    info = read_audio_file(out)
    assert info.channels == 1
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_a7_default_stereo_lufs_minus_16_and_limiter(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "stereo.txt",
        "Alex: Testing default stereo loudness mastering target.\nBen: Confirming peak ceiling.\n",
    )
    out = tmp_path / "stereo.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--channels", "stereo", "-o", str(out)]
    ).assert_ok()
    info = read_audio_file(out)
    assert info.channels == 2
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_a7_explicit_target_lufs_override(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "lufs14.txt", "Alex: Explicit target LUFS minus fourteen.\n")
    out = tmp_path / "lufs14.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--target-lufs",
            "-14.0",
            "-o",
            str(out),
        ]
    ).assert_ok()
    info = read_audio_file(out)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-14.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_a7_mono_to_stereo_speech_no_3db_jump(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "parity.txt",
        "Alex: Comparing mono and dual-mono stereo loudness parity at minus sixteen.\n",
    )
    w_mono = tmp_path / "m.wav"
    w_stereo = tmp_path / "s.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--channels",
            "mono",
            "--target-lufs",
            "-16.0",
            "-o",
            str(w_mono),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--channels",
            "stereo",
            "--target-lufs",
            "-16.0",
            "-o",
            str(w_stereo),
        ]
    ).assert_ok()
    l_mono = independent_lufs(read_audio_file(w_mono).samples, 24000)
    l_stereo = independent_lufs(read_audio_file(w_stereo).samples, 24000)
    assert abs(l_mono - (-16.0)) <= 0.8
    assert abs(l_stereo - (-16.0)) <= 0.8
    assert abs(l_mono - l_stereo) <= 0.6


@pytest.mark.ffmpeg
def test_a7_limiter_zero_sample_latency_chapter_alignment(run_podgen, tmp_path: Path) -> None:
    sfx = write_sfx_wav(tmp_path / "loud_hit.wav", duration_s=0.3, amplitude=0.95)
    script = write_script(
        tmp_path,
        "ch_align.txt",
        (
            "@chapter Start\n"
            "Alex: First chapter speech with dynamic peak.\n"
            f"@sfx {sfx.name} gain=6.0 mode=insert\n"
            "@chapter Second\n"
            "Ben: Second chapter starts cleanly on the boundary.\n"
        ),
    )
    out_mp3 = tmp_path / "aligned.mp3"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_mp3)]).assert_ok()
    info = read_audio_file(out_mp3)
    probe = probe_ffprobe(out_mp3)
    assert independent_true_peak_dbtp(info.samples) <= -0.5
    speech_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    assert abs(probe.chapters[0].start_s - speech_start) <= 0.05


# ===========================================================================
# A8: Music Mixing, Envelope Ducking, Clamped Intro/Outro & @sfx (6)
# ===========================================================================


def test_a8_bg_music_ducking_depth_and_recovery(run_podgen, tmp_path: Path) -> None:
    bg = write_music_bed_wav(tmp_path / "bg6k.wav", duration_s=12.0, freqs_hz=(6000.0,))
    script = write_script(
        tmp_path,
        "duck.txt",
        (
            "Alex: Here is a long opening speech turn to measure ducked background music clearly.\n"
            "@pause 2.2s\n"
            "Ben: And here is a closing speech turn after the pause recovery window.\n"
        ),
    )
    out_wav = tmp_path / "ducked.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--background-music",
            str(bg),
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    info = read_audio_file(out_wav)
    speech_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    # Find pause center by scanning 100ms speech-band windows
    sr = info.sample_rate
    step = round(0.1 * sr)
    win = round(0.8 * sr)
    best_pause_start = speech_start + 1.0
    lowest_speech_db = 0.0
    pos = round((speech_start + 0.4) * sr)
    while pos + win < info.num_frames - round(0.4 * sr):
        lvl = measure_band_rms_db(
            info.samples,
            sr,
            80.0,
            1800.0,
            start_s=pos / sr,
            end_s=(pos + win) / sr,
        )
        if lvl < lowest_speech_db:
            lowest_speech_db = lvl
            best_pause_start = pos / sr
        pos += step

    delta = estimate_ducking_delta_db(
        info.samples,
        sr,
        speech_window=(speech_start + 0.3, speech_start + 1.3),
        pause_window=(best_pause_start + 0.25, best_pause_start + 1.1),
    )
    assert delta >= 6.0


def test_a8_intro_music_preserves_opening_speech_and_no_bg_clash(
    run_podgen, tmp_path: Path
) -> None:
    intro = write_music_bed_wav(tmp_path / "intro.wav", duration_s=4.0, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=15.0, freqs_hz=(2500.0,))
    script = write_script(
        tmp_path,
        "intro_check.txt",
        "Alex: Opening speech must stay crisp and un-faded while intro fades out cleanly.\n",
    )
    speech_only = tmp_path / "speech_only.wav"
    with_music = tmp_path / "with_music.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--channels",
            "stereo",
            "--sample-rate",
            "44100",
            "-o",
            str(speech_only),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--intro-music",
            str(intro),
            "--background-music",
            str(bg),
            "-o",
            str(with_music),
        ]
    ).assert_ok()

    base_info = read_audio_file(speech_only)
    mix_info = read_audio_file(with_music)
    base_db = measure_band_rms_db(base_info.samples, base_info.sample_rate, 80.0, 1800.0)
    s_start, s_end = find_active_band_bounds_s(mix_info.samples, mix_info.sample_rate)
    mix_speech_db = measure_band_rms_db(
        mix_info.samples, mix_info.sample_rate, 80.0, 1800.0, start_s=s_start, end_s=s_end
    )
    assert abs(mix_speech_db - base_db) <= 2.0
    # During solo intro [0.2, 1.5], 2500 Hz bg music must not clash
    bg_during_intro = measure_band_rms_db(
        mix_info.samples, mix_info.sample_rate, 2200.0, 2800.0, start_s=0.2, end_s=1.5
    )
    assert bg_during_intro < -45.0


def test_a8_outro_music_preserves_closing_speech_and_swells(run_podgen, tmp_path: Path) -> None:
    outro = write_music_bed_wav(tmp_path / "outro.wav", duration_s=4.0, freqs_hz=(6000.0,))
    script = write_script(
        tmp_path,
        "outro_check.txt",
        "Alex: Closing speech must remain clear before the outro swells to the end.\n",
    )
    speech_only = tmp_path / "speech_only.wav"
    with_outro = tmp_path / "with_outro.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--channels",
            "stereo",
            "--sample-rate",
            "44100",
            "-o",
            str(speech_only),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--outro-music",
            str(outro),
            "-o",
            str(with_outro),
        ]
    ).assert_ok()
    base_info = read_audio_file(speech_only)
    mix_info = read_audio_file(with_outro)
    base_db = measure_band_rms_db(base_info.samples, base_info.sample_rate, 80.0, 1800.0)
    s_start, s_end = find_active_band_bounds_s(mix_info.samples, mix_info.sample_rate)
    mix_speech_db = measure_band_rms_db(
        mix_info.samples, mix_info.sample_rate, 80.0, 1800.0, start_s=s_start, end_s=s_end
    )
    assert abs(mix_speech_db - base_db) <= 2.0
    assert mix_info.duration_s > s_end + 1.0
    tail_music_db = measure_band_rms_db(
        mix_info.samples,
        mix_info.sample_rate,
        5500.0,
        6500.0,
        start_s=s_end + 0.4,
        end_s=mix_info.duration_s - 0.3,
    )
    assert tail_music_db > -30.0


def test_a8_bg_music_db_level_control(run_podgen, tmp_path: Path) -> None:
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=10.0, freqs_hz=(6000.0,))
    script = write_script(
        tmp_path,
        "bg_level.txt",
        "Alex: Turn one.\n@pause 2.0s\nBen: Turn two.\n",
    )
    loud_bg = tmp_path / "bg_loud.wav"
    quiet_bg = tmp_path / "bg_quiet.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--background-music",
            str(bg),
            "--bg-music-db",
            "-12.0",
            "-o",
            str(loud_bg),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--background-music",
            str(bg),
            "--bg-music-db",
            "-26.0",
            "-o",
            str(quiet_bg),
        ]
    ).assert_ok()
    i_loud = read_audio_file(loud_bg)
    i_quiet = read_audio_file(quiet_bg)
    db_loud = measure_band_rms_db(i_loud.samples, i_loud.sample_rate, 5500.0, 6500.0)
    db_quiet = measure_band_rms_db(i_quiet.samples, i_quiet.sample_rate, 5500.0, 6500.0)
    assert db_loud - db_quiet >= 10.0


def test_a8_sfx_insert_adds_chime_and_advances_timeline(run_podgen, tmp_path: Path) -> None:
    chime = write_sfx_wav(tmp_path / "chime.wav", duration_s=0.4, freq_hz=3500.0)
    s_base = write_script(
        tmp_path,
        "base.txt",
        "Alex: Turn one.\nBen: Turn two.\n",
    )
    s_ins = write_script(
        tmp_path,
        "ins.txt",
        f"Alex: Turn one.\n@sfx {chime.name} gain=-3.0 mode=insert\nBen: Turn two.\n",
    )
    w_base = tmp_path / "base.wav"
    w_ins = tmp_path / "ins.wav"
    run_podgen(
        [
            "generate",
            str(s_base),
            "--provider",
            "fake",
            "--channels",
            "stereo",
            "--sample-rate",
            "44100",
            "-o",
            str(w_base),
        ]
    ).assert_ok()
    run_podgen(["generate", str(s_ins), "--provider", "fake", "-o", str(w_ins)]).assert_ok()

    i_base = read_audio_file(w_base)
    i_ins = read_audio_file(w_ins)
    # insert replaces normal inter-turn gap (0.8s) or adds sfx (0.4s) + 2*0.25s = 0.9s -> measurable chime energy
    sfx_band_db = measure_band_rms_db(i_ins.samples, i_ins.sample_rate, 3200.0, 3800.0)
    base_band_db = measure_band_rms_db(i_base.samples, i_base.sample_rate, 3200.0, 3800.0)
    assert sfx_band_db - base_band_db >= 15.0
    assert i_ins.duration_s > i_base.duration_s - 0.1


def test_a8_sfx_overlay_anchors_at_next_turn_without_inflating_gap(
    run_podgen, tmp_path: Path
) -> None:
    chime = write_sfx_wav(tmp_path / "chime_ov.wav", duration_s=0.25, freq_hz=3500.0)
    s_base = write_script(
        tmp_path,
        "ov_base.txt",
        "Alex: Turn one.\nBen: Turn two has plenty of speech to cover the short overlay chime.\n",
    )
    s_ov = write_script(
        tmp_path,
        "ov.txt",
        (
            "Alex: Turn one.\n"
            f"@sfx {chime.name} gain=-6.0 mode=overlay\n"
            "Ben: Turn two has plenty of speech to cover the short overlay chime.\n"
        ),
    )
    w_base = tmp_path / "ov_base.wav"
    w_ov = tmp_path / "ov.wav"
    run_podgen(
        [
            "generate",
            str(s_base),
            "--provider",
            "fake",
            "--channels",
            "stereo",
            "--sample-rate",
            "44100",
            "-o",
            str(w_base),
        ]
    ).assert_ok()
    run_podgen(["generate", str(s_ov), "--provider", "fake", "-o", str(w_ov)]).assert_ok()

    i_base = read_audio_file(w_base)
    i_ov = read_audio_file(w_ov)
    assert abs(i_ov.duration_s - i_base.duration_s) <= 0.15
    assert (
        measure_band_rms_db(i_ov.samples, i_ov.sample_rate, 3200.0, 3800.0)
        - measure_band_rms_db(i_base.samples, i_base.sample_rate, 3200.0, 3800.0)
        >= 12.0
    )


# ===========================================================================
# A9: Native WAV/FLAC/OGG, FFmpeg MP3/M4A/OPUS, Metadata & Chapter Split (6)
# ===========================================================================


def test_a9_native_wav_flac_ogg_without_ffmpeg(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "native.txt",
        "Episode Title: Native Formats\nAuthor: Alex\n\nAlex: Testing native formats without ffmpeg.\n",
    )
    for ext, tol in (("wav", 0.8), ("flac", 0.8), ("ogg", 1.2)):
        out = tmp_path / f"out.{ext}"
        run_podgen(
            ["generate", str(script), "--provider", "fake", "-o", str(out)],
            no_ffmpeg=True,
        ).assert_ok()
        info = read_audio_file(out)
        assert info.duration_s > 1.0
        assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= tol


@pytest.mark.ffmpeg
def test_a9_mp3_tags_and_chapters_ffprobe(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "mp3_meta.txt",
        (
            "Episode Title: MP3 Metadata Title\n"
            "Show: MP3 Podcast Show\n"
            "Author: Jane Host\n\n"
            "@chapter Part One\n"
            "Alex: First part of the MP3 test episode.\n"
            "@chapter Part Two\n"
            "Ben: Second part of the MP3 test episode.\n"
        ),
    )
    out_mp3 = tmp_path / "episode.mp3"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_mp3)]).assert_ok()
    probe = probe_ffprobe(out_mp3)
    assert probe.codec_name == "mp3"
    assert probe.tags.get("title") == "MP3 Metadata Title"
    assert probe.tags.get("album") == "MP3 Podcast Show"
    assert probe.tags.get("artist") == "Jane Host"
    assert [c.title for c in probe.chapters] == ["Part One", "Part Two"]

    info = read_audio_file(out_mp3)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 1.0
    assert independent_true_peak_dbtp(info.samples) <= -0.5


@pytest.mark.ffmpeg
def test_a9_m4a_tags_and_chapters_ffprobe(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "m4a_meta.txt",
        (
            "Episode Title: M4A Episode\n"
            "Show: AAC Show\n"
            "Author: Alex\n\n"
            "@chapter Intro\n"
            "Alex: First M4A chapter.\n"
            "@chapter Deep Dive\n"
            "Ben: Second M4A chapter.\n"
        ),
    )
    out_m4a = tmp_path / "episode.m4a"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_m4a)]).assert_ok()
    probe = probe_ffprobe(out_m4a)
    assert probe.codec_name == "aac"
    assert probe.tags.get("title") == "M4A Episode"
    assert [c.title for c in probe.chapters] == ["Intro", "Deep Dive"]

    info = read_audio_file(out_m4a)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 1.0
    assert independent_true_peak_dbtp(info.samples) <= -0.5


@pytest.mark.ffmpeg
def test_a9_opus_and_flac_chapters_ffprobe(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "ch_vorbis.txt",
        (
            "Episode Title: Vorbis Chapters\n"
            "Author: Alex\n\n"
            "@chapter Alpha\n"
            "Alex: Alpha chapter speech.\n"
            "@chapter Beta\n"
            "Ben: Beta chapter speech.\n"
        ),
    )
    out_opus = tmp_path / "ep.opus"
    out_flac = tmp_path / "ep.flac"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_opus)]).assert_ok()
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_flac)]).assert_ok()

    p_opus = probe_ffprobe(out_opus)
    p_flac = probe_ffprobe(out_flac)
    assert p_opus.codec_name == "opus"
    assert p_flac.codec_name == "flac"
    assert [c.title for c in p_opus.chapters] == ["Alpha", "Beta"]
    assert [c.title for c in p_flac.chapters] == ["Alpha", "Beta"]


def test_a9_chapter_split_with_opening_and_chapters(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "split.txt",
        (
            "Alex: Pre-chapter opening turn.\n"
            "@chapter Topic One\n"
            "Ben: Discussion in topic one.\n"
            "@chapter Topic Two\n"
            "Alex: Discussion in topic two.\n"
        ),
    )
    out_wav = tmp_path / "ep.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out_wav)]
    ).assert_ok()

    parts = sorted(tmp_path.glob("ep_*.wav"))
    assert len(parts) == 3
    assert parts[0].name == "ep_00_opening.wav"
    assert parts[1].name.startswith("ep_01_")
    assert parts[2].name.startswith("ep_02_")

    full_dur = read_audio_file(out_wav).duration_s
    sum_dur = sum(read_audio_file(p).duration_s for p in parts)
    assert abs(sum_dur - full_dur) <= 0.15


def test_a9_output_parent_dirs_autocreated(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "nested.txt", "Alex: Creating nested output directories.\n")
    out_wav = tmp_path / "nested" / "deep" / "dir" / "ep.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    assert out_wav.is_file()
    assert read_audio_file(out_wav).duration_s > 0.5


# ===========================================================================
# A10: Two-Level .podgen_cache/, Precedence, PODGEN_* Env & --on-error (5)
# ===========================================================================


def test_a10_cache_hit_and_turn_edit_invalidation(run_podgen, tmp_path: Path) -> None:
    import os

    cache_dir = tmp_path / ".podgen_cache"
    s1 = write_script(
        tmp_path,
        "c.txt",
        (
            "Alex: Turn one anchors the speaker voice with clean words.\n"
            "Alex: Turn two will be edited on the next run.\n"
        ),
    )
    out1 = tmp_path / "r1.wav"
    run_podgen(
        ["generate", str(s1), "--provider", "fake", "--cache-dir", str(cache_dir), "-o", str(out1)]
    ).assert_ok()

    turns_dir = cache_dir / "turns"
    prompts_dir = cache_dir / "prompts"
    turn_wavs_r1 = sorted(turns_dir.glob("*.wav"))
    prompt_pts_r1 = sorted(prompts_dir.glob("*.pt"))
    assert len(turn_wavs_r1) == 2
    assert len(prompt_pts_r1) == 1

    # Deterministically backdate all cached files so mtime check detects re-writes
    past_ts = 1_700_000_000.0
    inodes: dict[Path, int] = {}
    for f in list(turns_dir.iterdir()) + list(prompts_dir.iterdir()):
        os.utime(f, (past_ts, past_ts))
        inodes[f] = f.stat().st_ino

    # Run 2: identical -> zero new files, zero mtime changes
    out2 = tmp_path / "r2.wav"
    run_podgen(
        ["generate", str(s1), "--provider", "fake", "--cache-dir", str(cache_dir), "-o", str(out2)]
    ).assert_ok()
    assert sorted(turns_dir.glob("*.wav")) == turn_wavs_r1
    assert sorted(prompts_dir.glob("*.pt")) == prompt_pts_r1
    for f in turn_wavs_r1 + prompt_pts_r1:
        assert f.stat().st_ino == inodes[f]  # not rewritten
        assert f.stat().st_mtime > past_ts + 86400  # but hits refresh last-use mtime

    # Run 3: edit Turn 2 -> exactly 1 new turn WAV, 0 new prompt .pt
    write_script(
        tmp_path,
        "c.txt",
        (
            "Alex: Turn one anchors the speaker voice with clean words.\n"
            "Alex: Turn two has completely modified text for Run three.\n"
        ),
    )
    out3 = tmp_path / "r3.wav"
    run_podgen(
        ["generate", str(s1), "--provider", "fake", "--cache-dir", str(cache_dir), "-o", str(out3)]
    ).assert_ok()
    assert len(list(turns_dir.glob("*.wav"))) == 3
    assert sorted(prompts_dir.glob("*.pt")) == prompt_pts_r1


def test_a10_no_cache_flag_bypasses_cache_dir(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "nc.txt", "Alex: Cache bypass check.\n")
    cache_dir = tmp_path / "custom_cache"
    out = tmp_path / "nc.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--no-cache",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out),
        ]
    ).assert_ok()
    assert out.is_file()
    assert not cache_dir.exists() or len(list(cache_dir.rglob("*.wav"))) == 0


def test_a10_podgen_env_vars_and_dotenv_respected(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "env.txt",
        "Alex: Testing environment and dotenv configuration values for podcast generation.\n",
    )
    (tmp_path / ".env").write_text(
        "PODGEN_PROVIDER=fake\nPODGEN_TARGET_LUFS=-14.0\nPODGEN_SPEED=1.4\nPODGEN_CACHE_DIR=dotenv_cache\n",
        encoding="utf-8",
    )
    out_env = tmp_path / "env_out.wav"
    run_podgen(["generate", str(script), "-o", str(out_env)], cwd=tmp_path).assert_ok()
    info = read_audio_file(out_env)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-14.0)) <= 0.8
    assert (tmp_path / "dotenv_cache").is_dir()


def test_a10_on_error_skip_via_python_api(tmp_path: Path) -> None:
    import podgen

    class _FlakyProvider:
        name = "flaky"
        supports_native_speed = True
        sample_rate = 24000

        def __init__(self) -> None:
            self.calls = 0

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="k",
                mode=profile.mode,
                payload="k",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            self.calls += 1
            if "FAIL" in request.text:
                raise podgen.TTSSynthesisError("Synthetic failure on Turn 2")
            t = np.arange(24000, dtype=np.float64) / 24000.0
            sig = (0.15 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)
            return podgen.SynthesizedAudio(samples=sig, sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "skip.txt",
        "Alex: Turn one succeeds.\nAlex: Turn two FAIL.\nAlex: Turn three succeeds.\n",
    )
    out_wav = tmp_path / "skip.wav"
    cfg = podgen.PipelineConfig(output_path=out_wav, on_error="skip", no_cache=True)
    res = podgen.PodcastPipeline(config=cfg, provider=_FlakyProvider()).run(script)

    assert len(res.errors) == 1
    assert res.errors[0].turn_index == 1
    assert res.errors[0].speaker == "Alex"
    info = read_audio_file(out_wav)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8


def test_a10_on_error_silence_via_python_api(tmp_path: Path) -> None:
    import podgen

    class _FlakyProvider:
        name = "flaky_silence"
        supports_native_speed = True
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="k",
                mode=profile.mode,
                payload="k",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            if "FAIL" in request.text:
                raise podgen.TTSSynthesisError("Synthetic failure")
            t = np.arange(24000, dtype=np.float64) / 24000.0
            sig = (0.15 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)
            return podgen.SynthesizedAudio(samples=sig, sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "silence.txt",
        "Alex: Turn one.\nAlex: Turn two FAIL.\nAlex: Turn three.\n",
    )
    out_sil = tmp_path / "sil.wav"
    out_skip = tmp_path / "skp.wav"
    res_sil = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out_sil, on_error="silence", no_cache=True),
        provider=_FlakyProvider(),
    ).run(script)
    res_skip = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out_skip, on_error="skip", no_cache=True),
        provider=_FlakyProvider(),
    ).run(script)

    assert len(res_sil.errors) == 1
    assert len(res_skip.errors) == 1
    info_sil = read_audio_file(out_sil)
    info_skip = read_audio_file(out_skip)
    assert info_sil.duration_s > info_skip.duration_s
    assert abs(independent_lufs(info_sil.samples, info_sil.sample_rate) - (-19.0)) <= 0.8
