"""Unit tests for src/podgen/config.py."""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import pytest

from podgen.config import (
    BUILTIN_PRESET_NAMES,
    DEFAULT_AUTO_CYCLE,
    NEUTRAL_AUTO_CYCLE,
    SPECIALTY_PRESET_NAMES,
    PodgenSettings,
    load_settings,
    load_voices_file,
    parse_voice_dict,
    parse_voice_spec,
    resolve_config,
    resolve_relative_path,
    resolve_target_lufs,
    select_auto_preset,
    validate_voice_profile,
)
from podgen.exceptions import ConfigurationError, VoiceValidationError
from podgen.models import EpisodeMetadata, ParsedScript, ScriptTurn, VoiceProfile


class TestPresetConstantsAndAutoCycle:
    def test_exact_17_builtin_presets(self) -> None:
        assert len(DEFAULT_AUTO_CYCLE) == 8
        assert len(NEUTRAL_AUTO_CYCLE) == 6
        assert len(SPECIALTY_PRESET_NAMES) == 3
        assert len(BUILTIN_PRESET_NAMES) == 17
        assert set(DEFAULT_AUTO_CYCLE).isdisjoint(NEUTRAL_AUTO_CYCLE)
        assert set(DEFAULT_AUTO_CYCLE).isdisjoint(SPECIALTY_PRESET_NAMES)
        assert set(NEUTRAL_AUTO_CYCLE).isdisjoint(SPECIALTY_PRESET_NAMES)

    def test_select_auto_preset_en_vs_multilingual_and_wraparound(self) -> None:
        assert select_auto_preset(0, None) == "host_male"
        assert select_auto_preset(1, "en") == "cohost_female"
        assert select_auto_preset(0, "English") == "host_male"
        assert select_auto_preset(8, "en") == "host_male"  # wraps cleanly

        assert select_auto_preset(0, "es") == "neutral_male_1"
        assert select_auto_preset(1, "zh") == "neutral_female_1"
        assert select_auto_preset(6, "fr") == "neutral_male_1"  # wraps cleanly

        # Standard BCP-47 and POSIX English locale tags must map to DEFAULT_AUTO_CYCLE.
        for en_tag in ("en-US", "en_GB", "en-GB", "en-AU", "EN_us", "en-Latn-US"):
            assert select_auto_preset(0, en_tag) == "host_male"
            assert select_auto_preset(1, en_tag) == "cohost_female"
            assert select_auto_preset(7, en_tag) == "indian_host"

        # Malformed trailing separator or non-English prefixes stay on NEUTRAL_AUTO_CYCLE.
        for non_en_tag in ("en-", "en_", "enter", "es-MX", "zh-CN"):
            assert select_auto_preset(0, non_en_tag) == "neutral_male_1"

        with pytest.raises(ConfigurationError):
            select_auto_preset(-1, "en")
        with pytest.raises(ConfigurationError):
            select_auto_preset(True, "en")  # type: ignore[arg-type]


class TestPodgenSettingsAndEnvLoading:
    def test_defaults_when_env_empty(self) -> None:
        settings = PodgenSettings.from_env({})
        assert settings.provider == "omnivoice"
        assert settings.model == "k2-fsa/OmniVoice"
        assert settings.device == "auto"
        assert settings.dtype == "auto"
        assert settings.language is None
        assert settings.speed == 1.0
        assert settings.pause_scale == 1.0
        assert settings.target_lufs is None
        assert settings.num_step == 32
        assert settings.cache_dir == Path(".podgen_cache")

    def test_all_10_podgen_env_vars_parsed(self) -> None:
        env = {
            "PODGEN_PROVIDER": "FAKE",
            "PODGEN_MODEL": "/models/local-omnivoice",
            "PODGEN_DEVICE": "CPU",
            "PODGEN_DTYPE": "FLOAT32",
            "PODGEN_LANGUAGE": "es",
            "PODGEN_SPEED": "1.25",
            "PODGEN_PAUSE_SCALE": "0.8",
            "PODGEN_TARGET_LUFS": "-18.5",
            "PODGEN_NUM_STEP": "16",
            "PODGEN_CACHE_DIR": "/tmp/custom_cache",
        }
        settings = PodgenSettings.from_env(env)
        assert settings.provider == "fake"
        assert settings.model == "/models/local-omnivoice"
        assert settings.device == "cpu"
        assert settings.dtype == "float32"
        assert settings.language == "es"
        assert settings.speed == 1.25
        assert settings.pause_scale == 0.8
        assert settings.target_lufs == -18.5
        assert settings.num_step == 16
        assert settings.cache_dir == Path("/tmp/custom_cache")

    @pytest.mark.parametrize(
        ("env_var", "bad_val"),
        [
            ("PODGEN_DEVICE", "tpu"),
            ("PODGEN_DTYPE", "int8"),
            ("PODGEN_SPEED", "fast"),
            ("PODGEN_SPEED", "0.1"),
            ("PODGEN_SPEED", "5.0"),
            ("PODGEN_SPEED", "nan"),
            ("PODGEN_PAUSE_SCALE", "-0.5"),
            ("PODGEN_PAUSE_SCALE", "11.0"),
            ("PODGEN_TARGET_LUFS", "-35.0"),
            ("PODGEN_TARGET_LUFS", "-2.0"),
            ("PODGEN_NUM_STEP", "0"),
            ("PODGEN_NUM_STEP", "500"),
            ("PODGEN_NUM_STEP", "abc"),
        ],
    )
    def test_invalid_env_var_raises_configuration_error_naming_var(
        self, env_var: str, bad_val: str
    ) -> None:
        with pytest.raises(ConfigurationError, match=env_var):
            PodgenSettings.from_env({env_var: bad_val})

    def test_jobs_defaults_to_one_and_parses_podgen_jobs_env(self) -> None:
        assert PodgenSettings.from_env({}).jobs == 1
        assert PodgenSettings().jobs == 1
        assert PodgenSettings.from_env({"PODGEN_JOBS": "4"}).jobs == 4
        assert PodgenSettings.from_env({"PODGEN_JOBS": "1"}).jobs == 1
        assert PodgenSettings.from_env({"PODGEN_JOBS": "32"}).jobs == 32
        assert PodgenSettings.from_env({"PODGEN_JOBS": "  "}).jobs == 1

    @pytest.mark.parametrize("bad_val", ["0", "-1", "33", "abc", "1.5", "2.0", "true"])
    def test_invalid_podgen_jobs_env_raises_configuration_error(self, bad_val: str) -> None:
        with pytest.raises(ConfigurationError, match="PODGEN_JOBS"):
            PodgenSettings.from_env({"PODGEN_JOBS": bad_val})

    @pytest.mark.parametrize("bad_jobs", [0, -3, 33, True, False, 2.0, "4", None])
    def test_direct_podgen_settings_rejects_invalid_jobs(self, bad_jobs: object) -> None:
        with pytest.raises(ConfigurationError, match="PODGEN_JOBS"):
            PodgenSettings(jobs=bad_jobs)  # type: ignore[arg-type]

    def test_podgen_jobs_loaded_from_dotenv(self, tmp_path: Path, clean_podgen_env: None) -> None:
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("PODGEN_JOBS=6\n", encoding="utf-8")
        assert load_settings(dotenv_path=dotenv_file).jobs == 6

    def test_deprecated_env_fallbacks_warn_and_are_overridden_by_primary(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            caplog.at_level(logging.WARNING, logger="podgen.config"),
            pytest.warns(DeprecationWarning, match="DEFAULT_SPEECH_RATE"),
        ):
            s1 = PodgenSettings.from_env({"DEFAULT_SPEECH_RATE": "1.3"})
        assert s1.speed == 1.3
        assert any("DEFAULT_SPEECH_RATE" in r.message for r in caplog.records)

        caplog.clear()
        with (
            caplog.at_level(logging.WARNING, logger="podgen.config"),
            pytest.warns(DeprecationWarning, match="DEFAULT_PAUSE_SCALE"),
        ):
            s2 = PodgenSettings.from_env({"DEFAULT_PAUSE_SCALE": "1.5"})
        assert s2.pause_scale == 1.5
        assert any("DEFAULT_PAUSE_SCALE" in r.message for r in caplog.records)

        # When primary PODGEN_* is set alongside deprecated var, primary wins with ZERO warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s3 = PodgenSettings.from_env(
                {
                    "PODGEN_SPEED": "0.9",
                    "DEFAULT_SPEECH_RATE": "1.8",
                    "PODGEN_PAUSE_SCALE": "0.5",
                    "DEFAULT_PAUSE_SCALE": "2.5",
                }
            )
        assert s3.speed == 0.9
        assert s3.pause_scale == 0.5
        assert caught == []

    def test_load_settings_dotenv_respects_os_environ_without_mutating_os_environ(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_podgen_env: None
    ) -> None:
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text(
            "PODGEN_PROVIDER=fake\nPODGEN_SPEED=1.4\nPODGEN_LANGUAGE=fr\nPODGEN_NUM_STEP=20\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("PODGEN_SPEED", "0.85")
        before = dict(os.environ)

        settings = load_settings(dotenv_path=dotenv_file)
        assert settings.provider == "fake"
        assert settings.speed == 0.85  # real os.environ beats .env
        assert settings.language == "fr"
        assert settings.num_step == 20
        assert dict(os.environ) == before  # os.environ NOT mutated!
        assert "PODGEN_PROVIDER" not in os.environ

    def test_load_settings_with_load_dotenv_file_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_podgen_env: None
    ) -> None:
        (tmp_path / ".env").write_text("PODGEN_PROVIDER=fake\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        settings = load_settings(load_dotenv_file=False)
        assert settings.provider == "omnivoice"

    def test_load_settings_merges_explicit_dotenv_path_with_explicit_environ(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_podgen_env: None
    ) -> None:
        dotenv_file = tmp_path / "custom.env"
        dotenv_file.write_text(
            "PODGEN_PROVIDER=fake\nPODGEN_SPEED=1.75\nPODGEN_LANGUAGE=es\n",
            encoding="utf-8",
        )
        before = dict(os.environ)

        # Explicit dotenv_path + empty environ loads dotenv_path values.
        s1 = load_settings(dotenv_path=dotenv_file, environ={})
        assert s1.provider == "fake"
        assert s1.speed == 1.75
        assert s1.language == "es"

        # Explicit environ overrides overlapping dotenv_path values.
        s2 = load_settings(dotenv_path=dotenv_file, environ={"PODGEN_SPEED": "2.25"})
        assert s2.provider == "fake"
        assert s2.speed == 2.25
        assert s2.language == "es"

        # load_dotenv_file=False skips dotenv_path even when explicitly passed.
        s3 = load_settings(
            dotenv_path=dotenv_file,
            load_dotenv_file=False,
            environ={"PODGEN_SPEED": "2.25"},
        )
        assert s3.provider == "omnivoice"
        assert s3.speed == 2.25
        assert s3.language is None

        # Isolated environ without dotenv_path does NOT auto-discover CWD .env.
        (tmp_path / ".env").write_text("PODGEN_PROVIDER=fake\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        s4 = load_settings(environ={})
        assert s4.provider == "omnivoice"
        assert dict(os.environ) == before


class TestRelativePathAndVoiceSpecs:
    def test_resolve_relative_path_preserves_windows_drive_and_unc(self, tmp_path: Path) -> None:
        win_drive = resolve_relative_path(r"C:\audio\ben.wav", base_dir=tmp_path)
        assert win_drive == Path(r"C:\audio\ben.wav")

        win_fwd = resolve_relative_path("D:/voices/host.pt", base_dir=tmp_path)
        assert win_fwd == Path("D:/voices/host.pt")

        unc = resolve_relative_path(r"\\server\share\voice.wav", base_dir=tmp_path)
        assert unc == Path(r"\\server\share\voice.wav")

        rel = resolve_relative_path("clips/a.wav", base_dir=tmp_path)
        assert rel == (tmp_path / "clips" / "a.wav").resolve()

        abs_posix = resolve_relative_path("/tmp/abs.wav", base_dir=tmp_path)
        assert abs_posix == Path("/tmp/abs.wav")

    def test_parse_voice_spec_all_valid_forms(self, tmp_path: Path) -> None:
        spk, p_auto = parse_voice_spec("Alex=auto")
        assert spk == "Alex"
        assert p_auto == VoiceProfile(mode="auto")

        spk, p_bare = parse_voice_spec("Alex=host_male")
        assert spk == "Alex"
        assert p_bare == VoiceProfile(mode="design", preset="host_male")

        spk, p_preset = parse_voice_spec("Alex=preset:cohost_female")
        assert p_preset == VoiceProfile(mode="design", preset="cohost_female")

        # Commas inside OmniVoice instruct preserved completely!
        spk, p_design = parse_voice_spec(
            "Alex=design:male, middle-aged, low pitch, british accent",
            instruct_validator=lambda s: s.lower(),
        )
        assert spk == "Alex"
        assert p_design == VoiceProfile(
            mode="design", instruct="male, middle-aged, low pitch, british accent"
        )

        # Windows drive colon + colon inside ref_text + pipe inside ref_text!
        spk, p_clone = parse_voice_spec(
            r"Ben=clone:C:\audio\ben.wav|ref_text=Hello: world | part=2",
            base_dir=tmp_path,
        )
        assert spk == "Ben"
        assert p_clone.mode == "clone"
        assert p_clone.ref_audio == Path(r"C:\audio\ben.wav")
        assert p_clone.ref_text == "Hello: world | part=2"

        # Windows path with commas/colons, '=' in filename, case-insensitive/spaced ref_text.
        _, p_clone_win = parse_voice_spec(
            r"Host=clone:C:\Users\me\ref.wav|ref_text=Hello, world: how are you?",
            base_dir=tmp_path,
        )
        assert p_clone_win.ref_audio == Path(r"C:\Users\me\ref.wav")
        assert p_clone_win.ref_text == "Hello, world: how are you?"

        _, p_clone_eq = parse_voice_spec(
            "Host=clone:/tmp/a=b.wav|ref_text=a|b=c",
            base_dir=tmp_path,
        )
        assert p_clone_eq.ref_audio == Path("/tmp/a=b.wav")
        assert p_clone_eq.ref_text == "a|b=c"

        _, p_clone_upper = parse_voice_spec(
            "Host=clone:ref.wav|REF_TEXT=Hello",
            base_dir=tmp_path,
        )
        assert p_clone_upper.ref_audio == (tmp_path / "ref.wav").resolve()
        assert p_clone_upper.ref_text == "Hello"

        _, p_clone_spaced = parse_voice_spec(
            "Host=clone:ref.wav| ref_text=Hello",
            base_dir=tmp_path,
        )
        assert p_clone_spaced.ref_audio == (tmp_path / "ref.wav").resolve()
        assert p_clone_spaced.ref_text == "Hello"

        # Relative clone path resolved against base_dir.
        spk, p_clone_rel = parse_voice_spec("Ben=clone:clips/ben.wav", base_dir=tmp_path)
        assert p_clone_rel.ref_audio == (tmp_path / "clips" / "ben.wav").resolve()
        assert p_clone_rel.ref_text is None

        # Windows drive colon in profile:.
        spk, p_prof = parse_voice_spec(r"Host=profile:C:\voices\host.pt", base_dir=tmp_path)
        assert spk == "Host"
        assert p_prof == VoiceProfile(mode="profile", profile_path=Path(r"C:\voices\host.pt"))

    @pytest.mark.parametrize(
        ("spec", "exc_cls"),
        [
            ("NoEqualsHere", ConfigurationError),
            ("=host_male", ConfigurationError),
            ("Alex=", ConfigurationError),
            ("Alex=preset:", ConfigurationError),
            ("Alex=preset:does_not_exist", VoiceValidationError),
            ("Alex=design:", ConfigurationError),
            ("Alex=clone:", ConfigurationError),
            ("Alex=clone:ben.wav|ref_text=", ConfigurationError),
            ("Alex=clone:ben.wav|REF_TEXT=   ", ConfigurationError),
            ("Alex=clone:ref.wav|badkey=val", ConfigurationError),
            ("Alex=clone:ref.wav|ref_txt=Hello", ConfigurationError),
            ("Alex=clone:ref.wav|noequals", ConfigurationError),
            ("Alex=clone:ref.wav|", ConfigurationError),
            ("Alex=clone:ref.wav|=Hello", ConfigurationError),
            ("Alex=clone:|ref_text=Hello", ConfigurationError),
            ("Alex=profile:", ConfigurationError),
            ("Alex=unknown_bare_word", ConfigurationError),
            ("Alex=bogus:something", ConfigurationError),
        ],
    )
    def test_parse_voice_spec_errors(self, spec: str, exc_cls: type[Exception]) -> None:
        with pytest.raises(exc_cls):
            parse_voice_spec(spec)

    def test_parse_voice_spec_bad_clone_option_messages(self) -> None:
        with pytest.raises(ConfigurationError, match=r"badkey.*clone:<path>\[\|ref_text=<text>\]"):
            parse_voice_spec("Host=clone:ref.wav|badkey=val")
        with pytest.raises(ConfigurationError, match=r"clone:<path>\[\|ref_text=<text>\]"):
            parse_voice_spec("Host=clone:ref.wav|noequals")

    def test_load_voices_file_yaml_and_json_and_relative_paths(self, tmp_path: Path) -> None:
        cast_dir = tmp_path / "cast"
        cast_dir.mkdir()
        yaml_file = cast_dir / "voices.yaml"
        yaml_file.write_text(
            "voices:\n"
            "  Alex: host_male\n"
            "  Ben:\n"
            "    mode: clone\n"
            "    ref_audio: refs/ben.wav\n"
            "    ref_text: Hello there.\n"
            "    speed: 1.1\n"
            "    denoise: false\n",
            encoding="utf-8",
        )
        loaded_yaml = load_voices_file(yaml_file)
        assert loaded_yaml["Alex"] == VoiceProfile(mode="design", preset="host_male")
        assert loaded_yaml["Ben"].ref_audio == (cast_dir / "refs" / "ben.wav").resolve()
        assert loaded_yaml["Ben"].speed == 1.1
        assert loaded_yaml["Ben"].denoise is False

        json_file = cast_dir / "voices.json"
        json_file.write_text(
            json.dumps(
                {
                    "Host": {
                        "mode": "profile",
                        "profile_path": "saved/host.pt",
                        "language": "en",
                    }
                }
            ),
            encoding="utf-8",
        )
        loaded_json = load_voices_file(json_file)
        assert loaded_json["Host"].profile_path == (cast_dir / "saved" / "host.pt").resolve()

        with pytest.raises(ConfigurationError, match="not found"):
            load_voices_file(tmp_path / "missing.yaml")
        bad_ext = tmp_path / "voices.toml"
        bad_ext.write_text("", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Unsupported"):
            load_voices_file(bad_ext)

    def test_parse_voice_dict_rejects_unknown_keys_and_validates_profile(
        self, sample_wav_file: Path, tmp_path: Path
    ) -> None:
        with pytest.raises(ConfigurationError, match="Unknown key"):
            parse_voice_dict("Alex", {"mode": "auto", "extra": 123})

        prof = VoiceProfile(mode="design", instruct="  male, low pitch ")
        canonical = validate_voice_profile(prof, instruct_validator=lambda s: s.strip())
        assert canonical.instruct == "male, low pitch"

        clone_ok = VoiceProfile(mode="clone", ref_audio=sample_wav_file)
        assert validate_voice_profile(clone_ok, check_files=True) == clone_ok

        clone_missing = VoiceProfile(mode="clone", ref_audio=tmp_path / "missing.wav")
        with pytest.raises(VoiceValidationError, match="not found"):
            validate_voice_profile(clone_missing, check_files=True)


class TestSixLevelPrecedenceResolution:
    def test_resolve_target_lufs_defaults_and_override(self) -> None:
        assert resolve_target_lufs(None, channels=2) == -16.0
        assert resolve_target_lufs(None, channels=1) == -19.0
        assert resolve_target_lufs(-14.0, channels=1) == -14.0
        with pytest.raises(ConfigurationError):
            resolve_target_lufs(None, channels=3)
        with pytest.raises(ConfigurationError):
            resolve_target_lufs(None, channels=True)

    def test_full_6_level_precedence_and_non_clobbering_defaults(self, tmp_path: Path) -> None:
        intro_script = tmp_path / "intro.wav"
        outro_script = tmp_path / "outro.wav"
        bg_cli = tmp_path / "bg.wav"

        script = ParsedScript(
            metadata=EpisodeMetadata(
                language="fr",
                speed=1.1,
                pause_scale=1.3,
                target_lufs=-17.5,
                denoise=False,
                intro_music=intro_script,
                outro_music=outro_script,
            ),
            voices={
                "Alex": VoiceProfile(
                    mode="design",
                    preset="host_male",
                    speed=1.2,
                    language="de",
                    denoise=False,
                ),
                "Ben": VoiceProfile(mode="design", preset="cohost_female", denoise=True),
            },
            items=(
                ScriptTurn(speaker="Alex", text="Turn 1", line_no=1, speed=1.5, language="ja"),
                ScriptTurn(speaker="Alex", text="Turn 2", line_no=2),
                ScriptTurn(speaker="Ben", text="Turn 3", line_no=3),
                ScriptTurn(speaker="Cara", text="Turn 4", line_no=4),
            ),
        )
        env_settings = PodgenSettings(
            provider="fake",
            language="es",
            speed=0.9,
            pause_scale=0.7,
            target_lufs=-20.0,
            num_step=16,
        )

        # Pass None values in cli_overrides to verify they NEVER clobber frontmatter/env!
        resolved = resolve_config(
            cli_overrides={
                "speed": None,
                "language": None,
                "pause_scale": None,
                "target_lufs": None,
                "denoise": None,
                "intro_music": "none",  # disables script intro_music!
                "background_music": str(bg_cli),
            },
            script=script,
            env_settings=env_settings,
            cast_voices={"Cara": VoiceProfile(mode="design", preset="deep_male", denoise=False)},
            cli_voices={"Ben": VoiceProfile(mode="auto", denoise=True)},
            cli_base_dir=tmp_path,
        )

        # Episode-level: frontmatter > env when CLI is None.
        assert resolved.provider == "fake"
        assert resolved.num_step == 16
        assert resolved.language == "fr"
        assert resolved.speed == 1.1
        assert resolved.pause_scale == 1.3
        assert resolved.target_lufs == -17.5
        assert resolved.effective_target_lufs(1) == -17.5
        assert resolved.effective_target_lufs(2) == -17.5

        # Music: CLI "none" disables script intro, script outro preserved, CLI bg added.
        assert resolved.intro_music is None
        assert resolved.outro_music == outro_script
        assert resolved.background_music == bg_cli.resolve()

        # Voices: CLI --voice > --voices cast > frontmatter.
        assert resolved.voices["Alex"].preset == "host_male"
        assert resolved.voices["Ben"].mode == "auto"  # CLI --voice overrode frontmatter
        assert resolved.voices["Cara"].preset == "deep_male"  # cast file applied

        # Turn-level speed precedence: @speed (1.5) > VoiceProfile.speed (1.2) > frontmatter (1.1).
        t1, t2, t3, _ = script.turns
        assert resolved.resolve_turn_speed(t1) == 1.5
        assert resolved.resolve_turn_speed(t2) == 1.2
        assert resolved.resolve_turn_speed(t3) == 1.1

        # Turn-level language precedence: @lang ("ja") > VoiceProfile.language ("de") > frontmatter ("fr").
        assert resolved.resolve_turn_language(t1) == "ja"
        assert resolved.resolve_turn_language(t2) == "de"
        assert resolved.resolve_turn_language(t3) == "fr"

        # Denoise precedence without CLI override: VoiceProfile.denoise -> frontmatter (False).
        assert resolved.resolve_turn_denoise("Alex") is False
        assert resolved.resolve_turn_denoise("Ben") is True
        assert resolved.resolve_turn_denoise("UnknownSpeaker") is False

        # Explicit CLI overrides win over frontmatter & env; CLI --no-denoise wins over Ben=True.
        resolved_cli = resolve_config(
            cli_overrides={
                "speed": 1.4,
                "language": "en",
                "pause_scale": 0.5,
                "target_lufs": -14.0,
                "denoise": False,
                "no_cache": True,
                "on_error": "skip",
                "chapter_split": True,
            },
            script=script,
            env_settings=env_settings,
        )
        assert resolved_cli.speed == 1.4
        assert resolved_cli.language == "en"
        assert resolved_cli.pause_scale == 0.5
        assert resolved_cli.target_lufs == -14.0
        assert resolved_cli.use_cache is False
        assert resolved_cli.on_error == "skip"
        assert resolved_cli.chapter_split is True
        assert resolved_cli.resolve_turn_denoise("Ben") is False  # CLI --no-denoise wins!
        # Turn 2 still uses Alex's per-speaker VoiceProfile.speed (1.2) over CLI --speed (1.4)!
        assert resolved_cli.resolve_turn_speed(t2) == 1.2
        # Turn 3 (Ben has no per-speaker speed) uses CLI --speed (1.4)!
        assert resolved_cli.resolve_turn_speed(t3) == 1.4

    def test_auto_preset_assignment_uses_en_or_neutral_cycle(self) -> None:
        script_en = ParsedScript(
            metadata=EpisodeMetadata(language="en"),
            voices={},
            items=(
                ScriptTurn(speaker="Alex", text="Hi", line_no=1),
                ScriptTurn(speaker="Ben", text="Hello", line_no=2),
            ),
        )
        res_en = resolve_config({}, script_en, PodgenSettings())
        assert res_en.voices["Alex"].preset == "host_male"
        assert res_en.voices["Ben"].preset == "cohost_female"

        script_es = ParsedScript(
            metadata=EpisodeMetadata(language="es", denoise=False),
            voices={},
            items=(
                ScriptTurn(speaker="Sofia", text="Hola", line_no=1),
                ScriptTurn(speaker="Mateo", text="Buenas", line_no=2),
            ),
        )
        res_es = resolve_config({}, script_es, PodgenSettings())
        assert res_es.voices["Sofia"].preset == "neutral_male_1"
        assert res_es.voices["Sofia"].denoise is False
        assert res_es.voices["Mateo"].preset == "neutral_female_1"
        assert res_es.voices["Mateo"].denoise is False

        # English locale tags in CLI or metadata select EN DEFAULT_AUTO_CYCLE.
        res_en_us = resolve_config(
            {"language": "en-US"},
            ParsedScript(EpisodeMetadata(), {}, (ScriptTurn("Alex", "Hi", 1),)),
            PodgenSettings(),
        )
        assert res_en_us.voices["Alex"].preset == "host_male"
        res_en_gb = resolve_config(
            {},
            ParsedScript(EpisodeMetadata(language="en_GB"), {}, (ScriptTurn("Alex", "Hi", 1),)),
            PodgenSettings(),
        )
        assert res_en_gb.voices["Alex"].preset == "host_male"

    def test_resolve_config_rejects_invalid_cli_overrides_and_supports_case_insensitive_none(
        self, tmp_path: Path
    ) -> None:
        script = ParsedScript(
            metadata=EpisodeMetadata(intro_music=tmp_path / "intro.wav"),
            voices={},
            items=(ScriptTurn(speaker="Alex", text="Hi", line_no=1),),
        )
        res = resolve_config({"intro_music": "NONE"}, script, PodgenSettings())
        assert res.intro_music is None

        for bad_override in (
            {"device": "tpu"},
            {"dtype": "fp8"},
            {"sample_rate": "16000"},
            {"channels": "quad"},
            {"on_error": "ignore"},
            {"bg_music_db": 5.0},
            {"seed": -5},
            {"guidance_scale": 25.0},
            {"no_cache": "true"},
            {"denoise": "false"},
            {"intro_music": 123},
            {"outro_music": True},
            {"background_music": ["bg.wav"]},
        ):
            with pytest.raises(ConfigurationError):
                resolve_config(bad_override, script, PodgenSettings())

        with pytest.raises(ConfigurationError, match="NUL"):
            resolve_relative_path("bad\x00path.wav", base_dir=tmp_path)

    def test_direct_podgen_settings_validation_and_voices_speaker_name_edge_case(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ConfigurationError):
            PodgenSettings(device="tpu")
        with pytest.raises(ConfigurationError):
            PodgenSettings(speed=True)  # type: ignore[arg-type]
        with pytest.raises(VoiceValidationError):
            parse_voice_dict("Alex", {"mode": "auto", "speed": True})
        with pytest.raises(VoiceValidationError):
            parse_voice_dict("Alex", {"mode": "auto", "seed": False})

        # A speaker literally named "voices" with a single profile dict must not be unwrapped.
        cast_file = tmp_path / "speaker_named_voices.yaml"
        cast_file.write_text(
            "voices:\n  mode: design\n  preset: host_male\n",
            encoding="utf-8",
        )
        loaded = load_voices_file(cast_file)
        assert loaded == {"voices": VoiceProfile(mode="design", preset="host_male")}

    def test_jobs_precedence_cli_over_env_over_default_and_validation(self) -> None:
        script = ParsedScript(
            metadata=EpisodeMetadata(),
            voices={},
            items=(ScriptTurn(speaker="Alex", text="Hi", line_no=1),),
        )
        assert resolve_config({}, script, PodgenSettings()).jobs == 1
        assert resolve_config({"jobs": None}, script, PodgenSettings(jobs=2)).jobs == 2
        assert resolve_config({}, script, PodgenSettings(jobs=2)).jobs == 2
        assert resolve_config({"jobs": 3}, script, PodgenSettings(jobs=2)).jobs == 3
        assert resolve_config({"jobs": 32}, script, PodgenSettings()).jobs == 32
        assert resolve_config({"jobs": 1}, script, PodgenSettings(jobs=8)).jobs == 1

        for bad_jobs in (0, -1, 33, True, False, 2.5, 4.0, "4"):
            with pytest.raises(ConfigurationError, match="jobs"):
                resolve_config({"jobs": bad_jobs}, script, PodgenSettings())
