"""Tier 2: Opaque-box boundary, corner-case & error-handling E2E tests (55 tests across A1-A10)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.e2e.conftest import (
    independent_lufs,
    independent_true_peak_dbtp,
    measure_band_rms_db,
    measure_rms_db,
    read_audio_file,
    write_empty_wav,
    write_music_bed_wav,
    write_ref_voice_wav,
    write_script,
    write_sfx_wav,
    write_silence_wav,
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
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save(self, path: Path | str) -> None:
            Path(path).write_text(json.dumps({"fake_omnivoice_prompt": self.tag}), encoding="utf-8")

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
            dur_s = max(0.45, min(5.0, 0.25 * max(1, len(text_str.split()))))
            n = round(dur_s * self.sampling_rate)
            t = np.arange(n, dtype=np.float64) / float(self.sampling_rate)
            sig = 0.20 * np.sin(2.0 * np.pi * f0_hz * t)
            return [sig.astype(np.float32)]

    return _FakeOmniVoiceModel()


# ===========================================================================
# A1: CLI Entrypoint, Legacy Flags & CLI Bounds (5)
# ===========================================================================


def test_a1_legacy_v1_flags_exit_2_with_migration_hint(run_podgen) -> None:
    legacy_cases = [
        ["-s", "script.txt"],
        ["--script", "script.txt"],
        ["--script=script.txt"],
        ["--speaker-map", "Alex=host_male"],
        ["--preview-voices"],
        ["--export-json", "out.json"],
    ]
    for legacy_args in legacy_cases:
        res = run_podgen(legacy_args)
        assert res.returncode == 2
        assert "podgen generate" in res.combined


def test_a1_unknown_subcommand_and_missing_script_exit_nonzero(run_podgen, tmp_path: Path) -> None:
    bad_cmd = run_podgen(["nonexistent-cmd"])
    assert bad_cmd.returncode == 2

    missing = run_podgen(
        [
            "generate",
            str(tmp_path / "does_not_exist.txt"),
            "--provider",
            "fake",
            "-o",
            str(tmp_path / "o.wav"),
        ]
    )
    assert missing.returncode != 0


def test_a1_invalid_cli_numeric_bounds_exit_2(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "s.txt", "Alex: Bounds test.\n")
    out = tmp_path / "o.wav"
    invalid_cases = [
        ["--speed", "0.1"],
        ["--speed", "5.0"],
        ["--target-lufs", "-5.0"],
        ["--target-lufs", "-35.0"],
        ["--bg-music-db", "5.0"],
        ["--bg-music-db", "-60.0"],
        ["--pause-scale", "-0.5"],
        ["--num-step", "0"],
        ["--guidance-scale", "25.0"],
        ["--seed", "-1"],
    ]
    for flags in invalid_cases:
        res = run_podgen(["generate", str(script), "--provider", "fake", *flags, "-o", str(out)])
        assert res.returncode == 2, (
            f"Expected exit 2 for {flags}, got {res.returncode}: {res.combined}"
        )


def test_a1_missing_required_out_on_generate_exits_2(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "s.txt", "Alex: Missing -o flag.\n")
    res = run_podgen(["generate", str(script), "--provider", "fake"])
    assert res.returncode == 2


def test_a1_quiet_flag_suppresses_non_error_stdout(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "q.txt", "Alex: Quiet output check.\n")
    out = tmp_path / "q.wav"
    res = run_podgen(
        ["generate", str(script), "--provider", "fake", "-q", "-o", str(out)]
    ).assert_ok()
    assert res.stdout.strip() == ""
    assert out.is_file()


# ===========================================================================
# A2: Parser Boundaries, Line Numbers, Fail-Fast Assets & Invalid Scripts (6)
# ===========================================================================


def test_a2_empty_and_zero_turn_scripts_fail(run_podgen, tmp_path: Path) -> None:
    empty = write_script(tmp_path, "empty.txt", "")
    no_turns = write_script(tmp_path, "noturns.txt", "# Only comments\n@chapter Empty\n")
    for p in (empty, no_turns):
        val = run_podgen(["validate", str(p)])
        assert val.returncode == 1
        gen = run_podgen(["generate", str(p), "--provider", "fake", "-o", str(tmp_path / "o.wav")])
        assert gen.returncode == 1


def test_a2_unterminated_and_unknown_frontmatter_key_reports_line(
    run_podgen, tmp_path: Path
) -> None:
    unterm = write_script(tmp_path, "unterm.md", "---\ntitle: Oops\nAlex: Hi.\n")
    bad_key = write_script(tmp_path, "badkey.md", "---\nunknown_field: 123\n---\nAlex: Hello.\n")
    assert run_podgen(["validate", str(unterm)]).returncode == 1
    assert run_podgen(["validate", str(bad_key)]).returncode == 1


def test_a2_frontmatter_error_reports_exact_1_indexed_line(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "fm_lines.md",
        (
            "---\n"  # line 1
            'title: "Line Test"\n'  # line 2
            'show: "Show"\n'  # line 3
            "speed: 1.0\n"  # line 4
            "---\n"  # line 5
            "Alex: First clean turn.\n"  # line 6
            "\n"  # line 7
            "@pause 99s\n"  # line 8 (invalid)
            "Ben: Never reached.\n"  # line 9
        ),
    )
    res = run_podgen(["validate", str(script)])
    assert res.returncode == 1
    assert "line 8" in res.combined.lower()


def test_a2_prose_with_colon_not_bogus_speaker_and_stray_line_fails(
    run_podgen, tmp_path: Path
) -> None:
    wrapped = write_script(
        tmp_path,
        "wrapped.txt",
        (
            "Alex: Starting a multi-line turn.\n"
            "This very long prose prefix before a colon exceeds thirty two characters: so it continues Alex.\n"
        ),
    )
    val_ok = run_podgen(["validate", str(wrapped)]).assert_ok()
    assert "Alex" in val_ok.combined

    stray = write_script(tmp_path, "stray.txt", "This is a stray line before any speaker.\n")
    assert run_podgen(["validate", str(stray)]).returncode == 1


def test_a2_fail_fast_missing_music_sfx_ref_audio_profile(run_podgen, tmp_path: Path) -> None:
    s_music = write_script(tmp_path, "m_music.txt", "Intro Music: missing_intro.wav\n\nAlex: Hi.\n")
    s_sfx = write_script(tmp_path, "m_sfx.txt", "Alex: Hi.\n@sfx missing_sfx.wav\n")
    s_plain = write_script(tmp_path, "plain.txt", "Alex: Hi.\n")

    assert "missing_intro.wav" in run_podgen(["validate", str(s_music)]).combined
    assert run_podgen(["validate", str(s_music)]).returncode == 1

    assert "missing_sfx.wav" in run_podgen(["validate", str(s_sfx)]).combined
    assert run_podgen(["validate", str(s_sfx)]).returncode == 1

    r_clone = run_podgen(["validate", str(s_plain), "--voice", "Alex=clone:missing_ref.wav"])
    assert r_clone.returncode == 1
    assert "missing_ref.wav" in r_clone.combined

    r_prof = run_podgen(["validate", str(s_plain), "--voice", "Alex=profile:missing_prof.pt"])
    assert r_prof.returncode == 1
    assert "missing_prof.pt" in r_prof.combined


def test_a2_unsupported_script_extension_and_bad_json_fail(run_podgen, tmp_path: Path) -> None:
    bad_ext = write_script(tmp_path, "script.docx", "Alex: Hello.\n")
    bad_json = write_script(tmp_path, "broken.json", "{not valid json")
    assert run_podgen(["validate", str(bad_ext)]).returncode == 1
    assert run_podgen(["validate", str(bad_json)]).returncode == 1


# ===========================================================================
# A3: Directive Boundaries & Inline Tag Warnings (5)
# ===========================================================================


def test_a3_invalid_pause_bounds_and_units_fail(run_podgen, tmp_path: Path) -> None:
    for idx, expr in enumerate(("0s", "-1s", "31s", "abc")):
        p = write_script(tmp_path, f"p_{idx}.txt", f"Alex: Hi.\n@pause {expr}\n")
        assert run_podgen(["validate", str(p)]).returncode == 1


def test_a3_invalid_speed_and_unknown_directive_fail(run_podgen, tmp_path: Path) -> None:
    for idx, line in enumerate(("@speed 0.1", "@speed 4.5", "@bogus 123")):
        p = write_script(tmp_path, f"d_{idx}.txt", f"{line}\nAlex: Hi.\n")
        assert run_podgen(["validate", str(p)]).returncode == 1


def test_a3_invalid_sfx_options_fail(run_podgen, tmp_path: Path) -> None:
    sfx = write_sfx_wav(tmp_path / "ok.wav")
    for idx, line in enumerate(("@sfx", f"@sfx {sfx.name} gain=25", f"@sfx {sfx.name} mode=bogus")):
        p = write_script(tmp_path, f"sfx_{idx}.txt", f"Alex: Hi.\n{line}\n")
        assert run_podgen(["validate", str(p)]).returncode == 1


def test_a3_unknown_bracket_and_unmatched_bracket_warnings(run_podgen, tmp_path: Path) -> None:
    s1 = write_script(
        tmp_path, "unk_tag.txt", "Alex: We should definitely try [happy_laugh] right now today.\n"
    )
    s2 = write_script(
        tmp_path,
        "unmatched.txt",
        "Alex: Something went wrong with [laughter unclosed here today.\n",
    )
    for s in (s1, s2):
        res_warn = run_podgen(["validate", str(s)]).assert_ok()
        assert "UNKNOWN_BRACKET_TAG" in res_warn.combined
        res_strict = run_podgen(["validate", str(s), "--strict"])
        assert res_strict.returncode == 1


def test_a3_short_nonverbal_drone_warning(run_podgen, tmp_path: Path) -> None:
    s = write_script(tmp_path, "short_nv.txt", "Alex: [laughter] hi there!\n")
    res_warn = run_podgen(["validate", str(s)]).assert_ok()
    assert "NONVERBAL_SHORT_TURN" in res_warn.combined
    assert run_podgen(["validate", str(s), "--strict"]).returncode == 1


# ===========================================================================
# A4: Closed-Vocab Rejections, Conflicts, --voice Grammar & Windows/Comma (6)
# ===========================================================================


def test_a4_closed_vocab_invalid_tokens_and_difflib_suggestion(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "v.txt", "Alex: Test invalid voice design tokens.\n")
    for bad in ("warm", "calm", "adult"):
        res = run_podgen(
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--voice",
                f"Alex=design:{bad}",
                "-o",
                str(tmp_path / "o.wav"),
            ]
        )
        assert res.returncode == 1
        assert bad in res.combined.lower()

    typo = run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            "Alex=design:femle, young adult",
            "-o",
            str(tmp_path / "o2.wav"),
        ]
    )
    assert typo.returncode == 1
    assert "female" in typo.combined.lower()


def test_a4_closed_vocab_category_conflicts_and_accent_dialect_mix(
    run_podgen, tmp_path: Path
) -> None:
    script = write_script(tmp_path, "c.txt", "Alex: Conflict test.\n")
    for conflict in ("male, female", "male, 男", "british accent, 四川话"):
        res = run_podgen(
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--voice",
                f"Alex=design:{conflict}",
                "-o",
                str(tmp_path / "o.wav"),
            ]
        )
        assert res.returncode == 1


def test_a4_unknown_preset_and_bad_voice_spec_syntax(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "p.txt", "Alex: Syntax test.\n")
    for spec in ("Alex=preset:nonexistent_preset", "NoEqualsSign", "Alex="):
        res = run_podgen(
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--voice",
                spec,
                "-o",
                str(tmp_path / "o.wav"),
            ]
        )
        assert res.returncode == 1


def test_a4_comma_and_windows_path_voice_specs_via_validate(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "win.txt",
        "Alex: Comma design test.\nBen: Windows clone test.\nHost: Windows profile test.\n",
    )
    # Valid comma-containing design spec succeeds cleanly on validate
    run_podgen(
        [
            "validate",
            str(script),
            "--voice",
            "Alex=design:male, middle-aged, low pitch, british accent",
        ]
    ).assert_ok()

    # Windows paths with colons/backslashes and ref_text with colons stay intact (not split on ':')
    res = run_podgen(
        [
            "validate",
            str(script),
            "--voice",
            "Alex=design:male, middle-aged, low pitch, british accent",
            "--voice",
            r"Ben=clone:C:\audio\ben.wav|ref_text=Hello: world",
            "--voice",
            r"Host=profile:C:\voices\host.pt",
        ]
    )
    assert res.returncode == 1
    assert r"C:\audio\ben.wav" in res.combined
    assert r"C:\voices\host.pt" in res.combined


def test_a4_voice_create_validation_errors(run_podgen, tmp_path: Path) -> None:
    ref = write_ref_voice_wav(tmp_path / "ref.wav")
    pt = tmp_path / "out.pt"
    assert run_podgen(["voice-create", "--provider", "fake", "-o", str(pt)]).returncode != 0
    assert (
        run_podgen(
            [
                "voice-create",
                "--provider",
                "fake",
                "--ref-audio",
                str(ref),
                "--design",
                "male",
                "-o",
                str(pt),
            ]
        ).returncode
        != 0
    )
    assert (
        run_podgen(
            ["voice-create", "--provider", "fake", "--design", "warm", "-o", str(pt)]
        ).returncode
        != 0
    )


def test_a4_cast_yaml_cross_field_conflicts_fail(run_podgen, tmp_path: Path) -> None:
    ref = write_ref_voice_wav(tmp_path / "ref.wav")
    script = write_script(tmp_path, "s.txt", "Alex: Test.\n")
    bad_casts = [
        {"Alex": {"mode": "design", "ref_audio": str(ref)}},
        {"Alex": {"mode": "auto", "instruct": "male"}},
        {"Alex": {"mode": "profile"}},
    ]
    for idx, cast_obj in enumerate(bad_casts):
        cast_path = write_yaml(tmp_path, f"bad_cast_{idx}.yaml", cast_obj)
        assert run_podgen(["validate", str(script), "--voices", str(cast_path)]).returncode == 1


# ===========================================================================
# A5: OmniVoice Guards: Run-On, #310, ref_audio, tn, Fake .pt, CPU fp16 (6)
# ===========================================================================


def test_a5_500_word_unpunctuated_runon_with_nonverbal_tag(run_podgen, tmp_path: Path) -> None:
    words = ["continuous"] * 500
    words[250] = "[laughter]"
    script = write_script(tmp_path, "runon500.txt", f"Alex: {' '.join(words)}\n")

    val_warn = run_podgen(["validate", str(script)]).assert_ok()
    assert "LONG_UNPUNCTUATED_TURN" in val_warn.combined
    assert run_podgen(["validate", str(script), "--strict"]).returncode == 1

    out_wav = tmp_path / "runon500.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_wav)]).assert_ok()
    info = read_audio_file(out_wav)
    assert np.all(np.isfinite(info.samples))
    assert info.duration_s > 5.0


def test_a5_leading_cmu_unlocked_warns_310(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "unlocked_310.md",
        (
            "---\n"
            "voices:\n"
            "  Alex:\n"
            "    mode: design\n"
            "    preset: host_male\n"
            "    lock_voice: false\n"
            "---\n"
            "Alex: [B EY1 S] ball starts with a leading CMU phoneme bracket.\n"
        ),
    )
    res_warn = run_podgen(["validate", str(script)]).assert_ok()
    assert "LEADING_CMU_BRACKET" in res_warn.combined
    assert run_podgen(["validate", str(script), "--strict"]).returncode == 1


def test_a5_omnivoice_di_rejects_silent_and_over_30s_ref_audio(tmp_path: Path) -> None:
    import podgen

    model = _make_fake_omnivoice_model()
    provider = podgen.OmniVoiceProvider(model=model)
    script = write_script(tmp_path, "s.txt", "Alex: Cloned turn.\n")

    silent_ref = write_silence_wav(tmp_path / "silent_ref.wav", duration_s=1.0)
    with pytest.raises(podgen.VoiceValidationError):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(
                output_path=tmp_path / "out_s.wav",
                voices={"Alex": podgen.VoiceProfile(mode="clone", ref_audio=silent_ref)},
                no_cache=True,
            ),
            provider=provider,
        ).run(script)

    long_ref = write_ref_voice_wav(tmp_path / "long_ref.wav", duration_s=31.0)
    with pytest.raises(podgen.VoiceValidationError):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(
                output_path=tmp_path / "out_l.wav",
                voices={
                    "Alex": podgen.VoiceProfile(
                        mode="clone", ref_audio=long_ref, ref_text="Long reference text"
                    )
                },
                no_cache=True,
            ),
            provider=provider,
        ).run(script)


def test_a5_omnivoice_di_rejects_fake_pt_profile(run_podgen, tmp_path: Path) -> None:
    import podgen

    fake_pt = tmp_path / "fake_profile.pt"
    run_podgen(
        ["voice-create", "--provider", "fake", "--preset", "host_male", "-o", str(fake_pt)]
    ).assert_ok()

    prompts: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_prompts=prompts)
    provider = podgen.OmniVoiceProvider(model=model)
    script = write_script(tmp_path, "p.txt", "Alex: Using wrong provider profile.\n")

    with pytest.raises(podgen.VoiceValidationError):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(
                output_path=tmp_path / "out.wav",
                voices={"Alex": podgen.VoiceProfile(mode="profile", profile_path=fake_pt)},
                no_cache=True,
            ),
            provider=provider,
        ).run(script)
    assert len(prompts) == 0


def test_a5_omnivoice_di_normalize_text_missing_tn_fails_if_absent(tmp_path: Path) -> None:
    import podgen

    model = _make_fake_omnivoice_model()
    provider = podgen.OmniVoiceProvider(model=model)
    script = write_script(tmp_path, "tn.txt", "Alex: Year 2026 text normalization test.\n")
    cfg = podgen.PipelineConfig(
        output_path=tmp_path / "tn.wav",
        voices={"Alex": podgen.VoiceProfile(mode="design", preset="host_male")},
        normalize_text=True,
        no_cache=True,
    )
    if importlib.util.find_spec("tn") is None:
        with pytest.raises(podgen.MissingDependencyError) as exc_info:
            podgen.PodcastPipeline(config=cfg, provider=provider).run(script)
        assert "tn" in str(exc_info.value).lower()
    else:
        res = podgen.PodcastPipeline(config=cfg, provider=provider).run(script)
        assert res.output_path.is_file()


def test_a5_cpu_float16_raises_configuration_error(tmp_path: Path) -> None:
    import podgen

    model = _make_fake_omnivoice_model()
    with pytest.raises(podgen.ConfigurationError):
        podgen.OmniVoiceProvider(model=model, device="cpu", dtype="float16")


# ===========================================================================
# A6: Audio Geometry & Speed Boundaries (5)
# ===========================================================================


def test_a6_single_short_word_turn_under_400ms(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "hi.txt", "Alex: Hi.\n")
    out = tmp_path / "hi.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out)]).assert_ok()
    info = read_audio_file(out)
    assert np.all(np.isfinite(info.samples))
    assert info.num_frames > 0
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_a6_speed_extremes_0_25_and_4_0(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "spd.txt",
        "Alex: Testing minimum and maximum allowed speech speed boundaries.\n",
    )
    w_slow = tmp_path / "s025.wav"
    w_fast = tmp_path / "s400.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--speed", "0.25", "-o", str(w_slow)]
    ).assert_ok()
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--speed", "4.0", "-o", str(w_fast)]
    ).assert_ok()
    i_slow = read_audio_file(w_slow)
    i_fast = read_audio_file(w_fast)
    assert i_slow.duration_s > i_fast.duration_s * 3.0
    assert independent_true_peak_dbtp(i_slow.samples) <= -1.0
    assert independent_true_peak_dbtp(i_fast.samples) <= -1.0


def test_a6_pause_scale_zero_removes_automatic_gaps(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "ps0.txt",
        "Alex: First turn.\nBen: Second turn.\nAlex: Third turn.\n",
    )
    w_zero = tmp_path / "ps0.wav"
    w_one = tmp_path / "ps1.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--pause-scale", "0.0", "-o", str(w_zero)]
    ).assert_ok()
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--pause-scale", "1.0", "-o", str(w_one)]
    ).assert_ok()
    assert read_audio_file(w_one).duration_s - read_audio_file(w_zero).duration_s >= 1.2


def test_a6_wsola_fallback_under_400ms_and_extremes(tmp_path: Path) -> None:
    import podgen

    ref = write_ref_voice_wav(tmp_path / "short250.wav", duration_s=0.25, f0_hz=155.0)
    short_arr = read_audio_file(ref).samples[:, 0].copy()

    class _ShortNonNativeProvider:
        name = "short_non_native"
        supports_native_speed = False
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
            return podgen.SynthesizedAudio(samples=short_arr.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "s.txt", "Alex: Short.\n")
    for spd in (0.5, 2.0):
        out = tmp_path / f"wsola_{spd}.wav"
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(output_path=out, speed=spd, no_cache=True),
            provider=_ShortNonNativeProvider(),
        ).run(script)
        info = read_audio_file(out)
        assert np.all(np.isfinite(info.samples))
        assert info.num_frames > 0


def test_a6_invalid_tts_audio_nan_rejected(tmp_path: Path) -> None:
    import podgen

    class _BadBufferProvider:
        name = "nan_provider"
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
            bad = np.full((2400,), np.nan, dtype=np.float32)
            return podgen.SynthesizedAudio(samples=bad, sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "nan.txt", "Alex: Should reject NaN audio.\n")
    with pytest.raises(podgen.PodgenError):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(output_path=tmp_path / "bad.wav", no_cache=True),
            provider=_BadBufferProvider(),
        ).run(script)


# ===========================================================================
# A7: Mastering & Loudness Boundaries (<400ms, Pure Silence, Extreme LUFS) (5)
# ===========================================================================


def test_a7_sub_400ms_audio_lufs_and_limiter(tmp_path: Path) -> None:
    import podgen

    ref = write_ref_voice_wav(tmp_path / "sub400.wav", duration_s=0.22, f0_hz=155.0)
    clip = read_audio_file(ref).samples[:, 0].copy()

    class _Sub400Provider:
        name = "sub400"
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
            return podgen.SynthesizedAudio(samples=clip.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "sub400.txt", "Alex: Short.\n")
    out = tmp_path / "sub400_out.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out, no_cache=True),
        provider=_Sub400Provider(),
    ).run(script)
    info = read_audio_file(out)
    assert np.all(np.isfinite(info.samples))
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 1.0
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_a7_all_turns_fail_under_on_error_silence_exits_1(tmp_path: Path) -> None:
    import podgen

    class _AlwaysFailProvider:
        name = "always_fail"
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
            raise podgen.TTSSynthesisError("Total provider failure")

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "allfail.txt", "Alex: One.\nBen: Two.\n")
    out = tmp_path / "never_created.wav"
    with pytest.raises(podgen.TTSSynthesisError):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(output_path=out, on_error="silence", no_cache=True),
            provider=_AlwaysFailProvider(),
        ).run(script)
    assert not out.exists()


def test_a7_partial_silence_turn_excluded_from_lufs_gating(tmp_path: Path) -> None:
    import podgen

    ref = write_ref_voice_wav(tmp_path / "sp.wav", duration_s=1.2, f0_hz=155.0)
    sp = read_audio_file(ref).samples[:, 0].copy()

    class _MiddleFailProvider:
        name = "mid_fail"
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
                raise podgen.TTSSynthesisError("Middle turn failed")
            return podgen.SynthesizedAudio(samples=sp.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "mid.txt",
        "Alex: Turn one okay.\nAlex: Turn two FAIL.\nAlex: Turn three okay.\n",
    )
    out = tmp_path / "mid.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out, on_error="silence", pause_scale=0.0, no_cache=True
        ),
        provider=_MiddleFailProvider(),
    ).run(script)
    info = read_audio_file(out)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8
    # Middle region (~1.3s to ~2.1s) should stay quiet
    mid_db = measure_rms_db(info.samples, info.sample_rate, start_s=1.3, end_s=2.0)
    assert mid_db < -60.0


def test_a7_target_lufs_bounds_minus_30_and_minus_6(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "lufs_bounds.txt",
        "Alex: Checking extreme target LUFS bounds minus thirty and minus six.\n",
    )
    w_low = tmp_path / "l30.wav"
    w_high = tmp_path / "l06.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--target-lufs", "-30.0", "-o", str(w_low)]
    ).assert_ok()
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--target-lufs", "-6.0", "-o", str(w_high)]
    ).assert_ok()
    i_low, i_high = read_audio_file(w_low), read_audio_file(w_high)
    assert abs(independent_lufs(i_low.samples, i_low.sample_rate) - (-30.0)) <= 0.8
    assert independent_true_peak_dbtp(i_high.samples) <= -1.0


def test_a7_hot_input_clipped_safely_by_true_peak_limiter(tmp_path: Path) -> None:
    import podgen

    class _HotProvider:
        name = "hot"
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
            t = np.arange(24000 * 2, dtype=np.float64) / 24000.0
            sig = 0.99 * np.sin(2.0 * np.pi * 170.0 * t)
            # Add sharp transient impulses that generate inter-sample peaks
            sig[12000:12004] = 0.99
            return podgen.SynthesizedAudio(samples=sig.astype(np.float32), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    sfx = write_sfx_wav(tmp_path / "hot_sfx.wav", duration_s=0.3, amplitude=0.98)
    script = write_script(
        tmp_path,
        "hot.txt",
        f"Alex: Hot input.\n@sfx {sfx.name} gain=12.0 mode=overlay\nAlex: Second line.\n",
    )
    out = tmp_path / "hot_out.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out, target_lufs=-10.0, no_cache=True),
        provider=_HotProvider(),
    ).run(script)
    info = read_audio_file(out)
    assert independent_true_peak_dbtp(info.samples) <= -1.0


# ===========================================================================
# A8: Music & @sfx Corner Cases (<2s, 0-ms, Silent, none Override) (6)
# ===========================================================================


def test_a8_short_music_under_2s_clamped_safely(run_podgen, tmp_path: Path) -> None:
    intro = write_music_bed_wav(tmp_path / "short_in.wav", duration_s=0.4)
    bg = write_music_bed_wav(tmp_path / "short_bg.wav", duration_s=0.5)
    outro = write_music_bed_wav(tmp_path / "short_out.wav", duration_s=0.3)
    script = write_script(tmp_path, "short_m.txt", "Alex: Short music clips must not crash.\n")
    out = tmp_path / "short_m.wav"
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
            "--outro-music",
            str(outro),
            "-o",
            str(out),
        ]
    ).assert_ok()
    info = read_audio_file(out)
    assert np.all(np.isfinite(info.samples))
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8


def test_a8_zero_ms_empty_music_wavs_safe(run_podgen, tmp_path: Path) -> None:
    e_in = write_empty_wav(tmp_path / "e_in.wav")
    e_bg = write_empty_wav(tmp_path / "e_bg.wav")
    e_out = write_empty_wav(tmp_path / "e_out.wav")
    script = write_script(tmp_path, "empty_m.txt", "Alex: Zero ms music files must be safe.\n")
    out = tmp_path / "empty_m.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--intro-music",
            str(e_in),
            "--background-music",
            str(e_bg),
            "--outro-music",
            str(e_out),
            "-o",
            str(out),
        ]
    ).assert_ok()
    info = read_audio_file(out)
    assert np.all(np.isfinite(info.samples))
    assert info.duration_s > 0.5


def test_a8_pure_silence_music_wavs_safe(run_podgen, tmp_path: Path) -> None:
    s_in = write_silence_wav(tmp_path / "s_in.wav", duration_s=2.0, sample_rate=44100, channels=2)
    s_bg = write_silence_wav(tmp_path / "s_bg.wav", duration_s=4.0, sample_rate=44100, channels=2)
    s_out = write_silence_wav(tmp_path / "s_out.wav", duration_s=2.0, sample_rate=44100, channels=2)
    script = write_script(
        tmp_path, "sil_m.txt", "Alex: Pure silence music must not divide by zero.\n"
    )
    out = tmp_path / "sil_m.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--intro-music",
            str(s_in),
            "--background-music",
            str(s_bg),
            "--outro-music",
            str(s_out),
            "-o",
            str(out),
        ]
    ).assert_ok()
    info = read_audio_file(out)
    assert np.all(np.isfinite(info.samples))
    expected_lufs = -16.0 if info.channels == 2 else -19.0
    assert abs(independent_lufs(info.samples, info.sample_rate) - expected_lufs) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_a8_cli_music_none_disables_script_music(run_podgen, tmp_path: Path) -> None:
    intro = write_music_bed_wav(tmp_path / "in6k.wav", duration_s=3.0, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "bg6k.wav", duration_s=6.0, freqs_hz=(6000.0,))
    script = write_script(
        tmp_path,
        "none_ov.txt",
        (
            f"Intro Music: {intro.name}\n"
            f"Background Music: {bg.name}\n\n"
            "Alex: CLI none override should completely strip declared script music.\n"
        ),
    )
    out = tmp_path / "no_music.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--intro-music",
            "none",
            "--background-music",
            "none",
            "--sample-rate",
            "44100",
            "-o",
            str(out),
        ]
    ).assert_ok()
    info = read_audio_file(out)
    assert measure_band_rms_db(info.samples, info.sample_rate, 5500.0, 6500.0) < -55.0


def test_a8_sfx_empty_zero_ms_and_silent_wav_safe(run_podgen, tmp_path: Path) -> None:
    e_sfx = write_empty_wav(tmp_path / "empty_sfx.wav")
    z_sfx = write_silence_wav(
        tmp_path / "sil_sfx.wav", duration_s=0.4, sample_rate=44100, channels=2
    )
    script = write_script(
        tmp_path,
        "sfx_edge.txt",
        (
            "Alex: Turn one.\n"
            f"@sfx {e_sfx.name} mode=insert\n"
            f"@sfx {z_sfx.name} mode=overlay\n"
            "Ben: Turn two.\n"
        ),
    )
    out = tmp_path / "sfx_edge.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out)]).assert_ok()
    info = read_audio_file(out)
    assert np.all(np.isfinite(info.samples))


def test_a8_sfx_overlay_at_eof_extends_timeline(run_podgen, tmp_path: Path) -> None:
    chime = write_sfx_wav(tmp_path / "tail_chime.wav", duration_s=1.8, freq_hz=3500.0)
    s_base = write_script(tmp_path, "base.txt", "Alex: Short final turn.\n")
    s_eof = write_script(
        tmp_path,
        "eof_sfx.txt",
        f"Alex: Short final turn.\n@sfx {chime.name} gain=-3.0 mode=overlay\n",
    )
    w_base = tmp_path / "b.wav"
    w_eof = tmp_path / "e.wav"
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
    run_podgen(["generate", str(s_eof), "--provider", "fake", "-o", str(w_eof)]).assert_ok()
    i_base, i_eof = read_audio_file(w_base), read_audio_file(w_eof)
    assert i_eof.duration_s >= i_base.duration_s + 1.2
    tail_db = measure_band_rms_db(
        i_eof.samples,
        i_eof.sample_rate,
        3200.0,
        3800.0,
        start_s=i_base.duration_s + 0.1,
        end_s=i_eof.duration_s - 0.1,
    )
    assert tail_db > -35.0


# ===========================================================================
# A9: Export, No-FFmpeg Degradation, Path Quirks & Chapter Split Edge Cases (6)
# ===========================================================================


def test_a9_no_ffmpeg_m4a_exits_1_with_actionable_error(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "m4a.txt", "Alex: Export M4A without ffmpeg.\n")
    out_m4a = tmp_path / "out.m4a"
    res = run_podgen(
        ["generate", str(script), "--provider", "fake", "-o", str(out_m4a)],
        no_ffmpeg=True,
    )
    assert res.returncode == 1
    assert "ffmpeg" in res.combined.lower()
    assert not out_m4a.exists()


def test_a9_dot_in_parent_dir_and_missing_ext_outputs(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "pathq.txt", "Alex: Parent directory with dot.\n")
    good_out = tmp_path / "release.v2" / "episode.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(good_out)]).assert_ok()
    assert good_out.is_file()

    no_ext = tmp_path / "release.v2" / "episode_no_ext"
    bad_res = run_podgen(["generate", str(script), "--provider", "fake", "-o", str(no_ext)])
    assert bad_res.returncode != 0
    assert not no_ext.exists()


def test_a9_unsupported_output_extension_exits_1(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "ext.txt", "Alex: Unsupported output extension.\n")
    out = tmp_path / "out.xyz"
    res = run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out)])
    assert res.returncode == 1
    assert not out.exists()


def test_a9_chapter_split_duplicate_and_emoji_titles_no_overwrite(
    run_podgen, tmp_path: Path
) -> None:
    script = write_script(
        tmp_path,
        "dup_ch.txt",
        (
            "@chapter Deep Dive\n"
            "Alex: First deep dive section.\n"
            "@chapter Deep Dive\n"
            "Ben: Second identically titled section.\n"
            "@chapter Deep Dive 🔥!\n"
            "Alex: Third emoji titled section.\n"
        ),
    )
    out = tmp_path / "show.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out)]
    ).assert_ok()
    splits = sorted(tmp_path.glob("show_*.wav"))
    assert len(splits) == 3
    assert [p.name[:7] for p in splits] == ["show_01", "show_02", "show_03"]


def test_a9_chapter_split_chapterless_script_creates_01_episode(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "noch.txt", "Alex: No chapters declared in this script.\n")
    out = tmp_path / "ep.wav"
    res = run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out)]
    ).assert_ok()
    ep_01 = tmp_path / "ep_01_episode.wav"
    assert ep_01.is_file()
    assert math.isfinite(independent_lufs(read_audio_file(ep_01).samples, 24000))
    assert "chapter" in res.combined.lower()


def test_a9_no_ffmpeg_wsola_fallback_with_non_native_provider(
    monkeypatch: pytest.MonkeyPatch, no_ffmpeg_env: dict[str, str], tmp_path: Path
) -> None:
    import podgen

    monkeypatch.setenv("PATH", no_ffmpeg_env["PATH"])
    ref = write_ref_voice_wav(tmp_path / "ref_wsola.wav", duration_s=2.0, f0_hz=155.0)
    arr = read_audio_file(ref).samples[:, 0].copy()

    class _NoFfmpegWSOLAProvider:
        name = "wsola_no_ffmpeg"
        supports_native_speed = False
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
            return podgen.SynthesizedAudio(samples=arr.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "w.txt", "Alex: WSOLA without ffmpeg.\n")
    out = tmp_path / "wsola_nf.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out, speed=1.35, no_cache=True),
        provider=_NoFfmpegWSOLAProvider(),
    ).run(script)
    info = read_audio_file(out)
    assert info.duration_s < 1.8
    assert np.all(np.isfinite(info.samples))


# ===========================================================================
# A10: Cache Corruption, Env Precedence Edge Cases & Error Policies (5)
# ===========================================================================


def test_a10_corrupt_turn_cache_json_and_wav_recovers(run_podgen, tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    script = write_script(tmp_path, "corrupt_t.txt", "Alex: Turn cache recovery check.\n")
    out1 = tmp_path / "r1.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out1),
        ]
    ).assert_ok()

    for jf in (cache_dir / "turns").glob("*.json"):
        jf.write_text("{corrupt json", encoding="utf-8")
    for wf in (cache_dir / "turns").glob("*.wav"):
        wf.write_bytes(b"NOT_A_WAV")

    out2 = tmp_path / "r2.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out2),
        ]
    ).assert_ok()
    info = read_audio_file(out2)
    assert info.duration_s > 0.5
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8


def test_a10_corrupt_prompt_cache_pt_recovers(run_podgen, tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    script = write_script(
        tmp_path,
        "corrupt_p.txt",
        "Alex: Turn one establishes anchor.\nAlex: Turn two original.\n",
    )
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(tmp_path / "r1.wav"),
        ]
    ).assert_ok()

    for pf in (cache_dir / "prompts").glob("*.pt"):
        pf.write_bytes(b"\x00\xffcorrupt_prompt_bytes")

    write_script(
        tmp_path,
        "corrupt_p.txt",
        "Alex: Turn one establishes anchor.\nAlex: Turn two modified after prompt corruption.\n",
    )
    out2 = tmp_path / "r2.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out2),
        ]
    ).assert_ok()
    assert read_audio_file(out2).duration_s > 1.0


def test_a10_invalid_podgen_env_var_exits_nonzero(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "env_bad.txt", "Alex: Env bounds.\n")
    for bad_env in (
        {"PODGEN_PROVIDER": "fake", "PODGEN_SPEED": "9.9"},
        {"PODGEN_PROVIDER": "fake", "PODGEN_TARGET_LUFS": "5.0"},
    ):
        res = run_podgen(
            ["generate", str(script), "-o", str(tmp_path / "o.wav")],
            env=bad_env,
        )
        assert res.returncode != 0


def test_a10_deprecated_env_vars_emit_warning_and_apply(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "dep_env.txt",
        "Alex: Deprecated environment variable fallback verification sentence.\n",
    )
    w_norm = tmp_path / "n.wav"
    w_dep = tmp_path / "d.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(w_norm)]).assert_ok()
    res_dep = run_podgen(
        ["generate", str(script), "--provider", "fake", "-o", str(w_dep)],
        env={"DEFAULT_SPEECH_RATE": "1.6"},
    ).assert_ok()
    assert "deprecated" in res_dep.combined.lower() or "PODGEN_SPEED" in res_dep.combined
    assert read_audio_file(w_dep).duration_s < read_audio_file(w_norm).duration_s * 0.8


def test_a10_on_error_fail_default_writes_no_partial_output(tmp_path: Path) -> None:
    import podgen

    class _FailSecondProvider:
        name = "fail_second"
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
                raise podgen.TTSSynthesisError("Turn 2 failed under fail policy")
            t = np.arange(24000, dtype=np.float64) / 24000.0
            return podgen.SynthesizedAudio(
                samples=(0.15 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32),
                sample_rate=24000,
            )

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path, "fail_default.txt", "Alex: Turn 1.\nAlex: Turn 2 FAIL.\nAlex: Turn 3.\n"
    )
    out = tmp_path / "partial_must_not_exist.wav"
    with pytest.raises(podgen.TTSSynthesisError):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(output_path=out, no_cache=True),
            provider=_FailSecondProvider(),
        ).run(script)
    assert not out.exists()
