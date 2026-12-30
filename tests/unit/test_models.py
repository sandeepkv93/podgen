"""Unit tests for src/podgen/models.py, src/podgen/exceptions.py, and import hygiene."""

from __future__ import annotations

import dataclasses
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import podgen
from podgen.exceptions import (
    AudioExportError,
    AudioProcessingError,
    CacheError,
    ConfigurationError,
    MissingDependencyError,
    PodgenError,
    ScriptParseError,
    TTSSynthesisError,
    VoiceValidationError,
)
from podgen.models import (
    ChapterItem,
    ChapterMarker,
    EpisodeMetadata,
    ParsedScript,
    PauseItem,
    PipelineResult,
    ProgressEvent,
    ScriptTurn,
    SfxItem,
    SynthesisRequest,
    SynthesizedAudio,
    TurnError,
    ValidationIssue,
    ValidationReport,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)


class TestExceptionHierarchy:
    def test_all_exceptions_inherit_from_podgen_error(self) -> None:
        subclasses = (
            ConfigurationError,
            ScriptParseError,
            VoiceValidationError,
            MissingDependencyError,
            TTSSynthesisError,
            AudioProcessingError,
            AudioExportError,
            CacheError,
        )
        for exc_cls in subclasses:
            assert issubclass(exc_cls, PodgenError)
            assert issubclass(exc_cls, Exception)

    def test_script_parse_error_formatting_and_attributes(self) -> None:
        e1 = ScriptParseError("bad token")
        assert e1.message == "bad token"
        assert e1.line is None
        assert e1.path is None
        assert str(e1) == "bad token"

        e2 = ScriptParseError("bad token", line=12)
        assert e2.line == 12
        assert e2.path is None
        assert str(e2) == "line 12: bad token"

        p = Path("episodes/ep1.txt")
        e3 = ScriptParseError("missing file", path=p)
        assert e3.line is None
        assert e3.path == p
        assert str(e3) == f"{p}: missing file"

        e4 = ScriptParseError("empty turn", line=7, path=p)
        assert e4.line == 7
        assert e4.path == p
        assert str(e4) == f"{p}: line 7: empty turn"


class TestVoicePresetAndProfile:
    def test_voice_preset_valid_and_frozen(self) -> None:
        preset = VoicePreset(
            name="host_male",
            instruct="male, middle-aged, moderate pitch, american accent",
            category="en",
            description="Warm host",
        )
        assert preset.name == "host_male"
        with pytest.raises(dataclasses.FrozenInstanceError):
            preset.name = "other"  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"name": "", "instruct": "male", "category": "en", "description": "x"},
            {"name": "a", "instruct": "   ", "category": "en", "description": "x"},
            {"name": "a", "instruct": "male", "category": "other", "description": "x"},
        ],
    )
    def test_voice_preset_rejects_invalid_fields(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(VoiceValidationError):
            VoicePreset(**kwargs)

    def test_voice_profile_valid_modes_and_defaults(self) -> None:
        p_preset = VoiceProfile(mode="design", preset="host_male")
        assert p_preset.lock_voice is True
        assert p_preset.denoise is True

        p_instruct = VoiceProfile(
            mode="design",
            instruct="female, young adult, british accent",
            language="en",
            speed=1.1,
            seed=42,
            lock_voice=False,
            denoise=False,
        )
        assert p_instruct.denoise is False
        assert p_instruct.lock_voice is False

        # Pure structural check: Windows path does NOT touch disk on Linux.
        p_clone = VoiceProfile(
            mode="clone",
            ref_audio=Path(r"C:\audio\ben.wav"),
            ref_text="Hello: world",
            instruct="male, low pitch",
        )
        assert p_clone.ref_audio == Path(r"C:\audio\ben.wav")

        p_profile = VoiceProfile(mode="profile", profile_path=Path(r"C:\voices\host.pt"))
        assert p_profile.profile_path == Path(r"C:\voices\host.pt")

        p_auto = VoiceProfile(mode="auto")
        assert p_auto.mode == "auto"

        with pytest.raises(dataclasses.FrozenInstanceError):
            p_auto.denoise = False  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mode": "invalid"},
            {"mode": "design"},  # neither instruct nor preset
            {"mode": "design", "instruct": "   "},
            {"mode": "design", "preset": "   "},
            {"mode": "design", "preset": "host_male", "instruct": "male"},
            {"mode": "design", "instruct": "male", "ref_audio": Path("a.wav")},
            {"mode": "design", "instruct": "male", "ref_text": "hello"},
            {"mode": "design", "instruct": "male", "profile_path": Path("a.pt")},
            {"mode": "clone"},  # missing ref_audio
            {"mode": "clone", "ref_audio": Path("   ")},
            {"mode": "clone", "ref_audio": Path("a.wav"), "profile_path": Path("a.pt")},
            {"mode": "clone", "ref_audio": Path("a.wav"), "preset": "host_male"},
            {"mode": "clone", "ref_audio": Path("a.wav"), "ref_text": "   "},
            {"mode": "clone", "ref_audio": Path("a.wav"), "instruct": "   "},
            {"mode": "profile"},  # missing profile_path
            {"mode": "profile", "profile_path": Path("a.pt"), "ref_audio": Path("a.wav")},
            {"mode": "profile", "profile_path": Path("a.pt"), "ref_text": "hi"},
            {"mode": "profile", "profile_path": Path("a.pt"), "instruct": "male"},
            {"mode": "profile", "profile_path": Path("a.pt"), "preset": "host_male"},
            {"mode": "auto", "instruct": "male"},
            {"mode": "auto", "preset": "host_male"},
            {"mode": "auto", "ref_audio": Path("a.wav")},
            {"mode": "auto", "ref_text": "hi"},
            {"mode": "auto", "profile_path": Path("a.pt")},
            {"mode": "auto", "speed": 0.24},
            {"mode": "auto", "speed": 4.01},
            {"mode": "auto", "speed": float("nan")},
            {"mode": "auto", "speed": float("inf")},
            {"mode": "auto", "speed": True},  # bool is a subclass of int!
            {"mode": "auto", "seed": -1},
            {"mode": "auto", "seed": True},  # bool is a subclass of int!
            {"mode": "auto", "seed": 1.5},
            {"mode": "auto", "language": "   "},
            {"mode": "auto", "lock_voice": "yes"},
            {"mode": "auto", "denoise": 1},
        ],
    )
    def test_voice_profile_rejects_invalid_cross_field_and_bounds(
        self, kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(VoiceValidationError):
            VoiceProfile(**kwargs)


class TestVoiceHandleAndSynthesisModels:
    def test_voice_handle_accepts_anchor_audio_any(self) -> None:
        handle = VoiceHandle(
            speaker="Alex",
            provider_name="fake",
            prompt_key="abc123",
            mode="design",
            payload={"f0": 150.0},
            anchor_text="Hello everyone, welcome back to the show.",
            anchor_audio=np.zeros((2400, 1), dtype=np.float32),
        )
        assert handle.speaker == "Alex"
        assert handle.anchor_audio is not None

    def test_voice_handle_rejects_empty_identifiers(self) -> None:
        with pytest.raises(VoiceValidationError):
            VoiceHandle(speaker="", provider_name="fake", prompt_key="k", mode="auto", payload=None)
        with pytest.raises(VoiceValidationError):
            VoiceHandle(
                speaker="Alex", provider_name=" ", prompt_key="k", mode="auto", payload=None
            )
        with pytest.raises(VoiceValidationError):
            VoiceHandle(
                speaker="Alex", provider_name="fake", prompt_key="", mode="auto", payload=None
            )

    def test_synthesis_request_valid_and_bounds(self) -> None:
        profile = VoiceProfile(mode="auto")
        req = SynthesisRequest(text="Hello!", speaker="Alex", profile=profile)
        assert req.speed == 1.0
        assert req.denoise is True
        assert req.num_step == 32
        assert req.guidance_scale == 2.0
        assert req.normalize_text is False

        for bad_kwargs in (
            {"text": " ", "speaker": "Alex", "profile": profile},
            {"text": "Hi", "speaker": "", "profile": profile},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "speed": 0.1},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "speed": True},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "seed": -1},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "seed": False},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "num_step": 0},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "num_step": 257},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "num_step": True},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "guidance_scale": -0.1},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "guidance_scale": 20.1},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "denoise": 1},
            {"text": "Hi", "speaker": "Alex", "profile": profile, "normalize_text": "no"},
        ):
            with pytest.raises(ConfigurationError):
                SynthesisRequest(**bad_kwargs)  # type: ignore[arg-type]

    def test_synthesized_audio_validation(self) -> None:
        a1 = SynthesizedAudio(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)
        assert a1.samples.shape == (240,)

        a2 = SynthesizedAudio(samples=np.zeros((240, 1), dtype=np.float32), sample_rate=24000)
        assert a2.samples.shape == (240, 1)

        # Empty float32 array is structurally valid (finite vacuously).
        a3 = SynthesizedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=24000)
        assert a3.samples.size == 0

        # Reject wrong dtype, stereo shape, 3-D shape, NaN/Inf, bad SR, bool SR.
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(samples=np.zeros(10, dtype=np.float64), sample_rate=24000)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(samples=np.zeros((10, 2), dtype=np.float32), sample_rate=24000)
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(samples=np.zeros((2, 2, 1), dtype=np.float32), sample_rate=24000)
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(
                samples=np.array([0.0, np.nan, 0.1], dtype=np.float32), sample_rate=24000
            )
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(
                samples=np.array([0.0, np.inf, 0.1], dtype=np.float32), sample_rate=24000
            )
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(samples=np.zeros(10, dtype=np.float32), sample_rate=0)
        with pytest.raises(AudioProcessingError):
            SynthesizedAudio(samples=np.zeros(10, dtype=np.float32), sample_rate=True)


class TestScriptAndReportModels:
    def test_script_items_bounds(self) -> None:
        t = ScriptTurn(speaker="Alex", text="Hi!", line_no=5, speed=1.2, language="en")
        assert t.speed == 1.2
        assert t.language == "en"

        with pytest.raises(ScriptParseError) as exc_info:
            ScriptTurn(speaker="Alex", text="   ", line_no=5)
        assert exc_info.value.line == 5

        with pytest.raises(ScriptParseError):
            ScriptTurn(speaker="Alex", text="Hi", line_no=5, speed=5.0)
        with pytest.raises(ScriptParseError):
            ScriptTurn(speaker="Alex", text="Hi", line_no=5, speed=True)  # type: ignore[arg-type]
        with pytest.raises(ScriptParseError):
            ScriptTurn(speaker="Alex", text="Hi", line_no=-1)
        with pytest.raises(ScriptParseError):
            ScriptTurn(speaker="Alex", text="Hi", line_no=True)

        p = PauseItem(duration_s=1.5, line_no=10)
        assert p.duration_s == 1.5
        for bad_dur in (0.0, -1.0, 30.1, float("nan"), True):
            with pytest.raises(ScriptParseError):
                PauseItem(duration_s=bad_dur, line_no=10)  # type: ignore[arg-type]

        sfx = SfxItem(path=Path("bell.wav"), gain_db=-6.0, mode="overlay", line_no=12)
        assert sfx.mode == "overlay"
        with pytest.raises(ScriptParseError):
            SfxItem(path=Path("bell.wav"), gain_db=-61.0, line_no=12)
        with pytest.raises(ScriptParseError):
            SfxItem(path=Path("bell.wav"), gain_db=12.5, line_no=12)
        with pytest.raises(ScriptParseError):
            SfxItem(path=Path("bell.wav"), mode="append", line_no=12)  # type: ignore[arg-type]

        ch = ChapterItem(title="Intro", line_no=2)
        assert ch.title == "Intro"
        with pytest.raises(ScriptParseError):
            ChapterItem(title="   ", line_no=2)

    def test_episode_metadata_and_chapter_marker_bounds(self) -> None:
        meta = EpisodeMetadata(target_lufs=-16.0, speed=1.0, pause_scale=1.0, denoise=False)
        assert meta.denoise is False

        for bad_meta in (
            {"target_lufs": -31.0},
            {"target_lufs": -5.0},
            {"target_lufs": False},
            {"speed": 0.1},
            {"speed": True},
            {"pause_scale": -0.1},
            {"pause_scale": 10.5},
            {"denoise": "false"},
        ):
            with pytest.raises(ConfigurationError):
                EpisodeMetadata(**bad_meta)  # type: ignore[arg-type]

        cm = ChapterMarker(index=0, title="Opening", start_s=0.0, end_s=12.5)
        assert cm.end_s == 12.5
        with pytest.raises(ConfigurationError):
            ChapterMarker(index=-1, title="Bad", start_s=0.0, end_s=1.0)
        with pytest.raises(ConfigurationError):
            ChapterMarker(index=1, title="Bad", start_s=5.0, end_s=4.0)
        with pytest.raises(ConfigurationError):
            ChapterMarker(index=True, title="Bad", start_s=0.0, end_s=1.0)

    def test_parsed_script_and_validation_report_convenience_properties(self) -> None:
        script = ParsedScript(
            metadata=EpisodeMetadata(title="Ep 1"),
            voices={},
            items=(
                ChapterItem(title="Ch 1", line_no=1),
                ScriptTurn(speaker="Alex", text="One", line_no=2),
                PauseItem(duration_s=1.0, line_no=3),
                ScriptTurn(speaker="Ben", text="Two", line_no=4),
                ScriptTurn(speaker="Alex", text="Three", line_no=5),
                ChapterItem(title="Ch 2", line_no=6),
            ),
        )
        assert len(script.turns) == 3
        assert [c.title for c in script.chapters] == ["Ch 1", "Ch 2"]
        assert script.speakers == ("Alex", "Ben")

        err = ValidationIssue(severity="error", code="NO_TURNS", message="No turns")
        warn = ValidationIssue(severity="warning", code="UNKNOWN_BRACKET_TAG", message="Bad tag")
        info = ValidationIssue(severity="info", code="LEADING_CMU_BRACKET", message="Info")
        report = ValidationReport(
            valid=False,
            issues=(err, warn, info),
            speakers=("Alex",),
            turn_count=1,
            chapter_count=0,
        )
        assert report.errors == (err,)
        assert report.warnings == (warn,)

        # Ensure TurnError, ProgressEvent, and PipelineResult instantiate cleanly as frozen records.
        turn_err = TurnError(
            turn_index=0, line_no=2, speaker="Alex", error_type="TTSSynthesisError", message="boom"
        )
        ev = ProgressEvent(stage="synthesize", current=1, total=3, message="Turn 1/3")
        res = PipelineResult(
            output_path=Path("out.wav"),
            duration_s=10.0,
            sample_rate=24000,
            channels=1,
            integrated_lufs=-19.0,
            true_peak_dbtp=-1.2,
            chapters=(ChapterMarker(index=1, title="Ch 1", start_s=0.0, end_s=10.0),),
            chapter_files=(),
            saved_voice_profiles={},
            cache_hits=0,
            cache_misses=1,
            errors=(turn_err,),
        )
        assert ev.stage == "synthesize"
        assert res.duration_s == 10.0


class TestPublicImportHygiene:
    def test_version_and_null_handler(self) -> None:
        assert podgen.__version__ == "2.1.0"
        podgen_logger = logging.getLogger("podgen")
        assert any(isinstance(h, logging.NullHandler) for h in podgen_logger.handlers)

    def test_import_podgen_is_side_effect_free_in_fresh_subprocess(self, tmp_path: Path) -> None:
        # Place a .env in cwd to confirm `import podgen` does NOT read or mutate os.environ!
        (tmp_path / ".env").write_text(
            "PODGEN_PROVIDER=fake\nPODGEN_SPEED=1.75\nPODGEN_SHOULD_NOT_LOAD=yes\n",
            encoding="utf-8",
        )
        script = (
            "import json, logging, os, sys\n"
            "before_env = dict(os.environ)\n"
            "import podgen\n"
            "after_env = dict(os.environ)\n"
            "forbidden = [m for m in ('click', 'torch', 'omnivoice', 'dotenv', 'pydub') if m in sys.modules]\n"
            "has_null = any(isinstance(h, logging.NullHandler) for h in logging.getLogger('podgen').handlers)\n"
            "print(json.dumps({\n"
            "    'version': podgen.__version__,\n"
            "    'forbidden': forbidden,\n"
            "    'env_unchanged': before_env == after_env,\n"
            "    'has_null_handler': has_null,\n"
            "}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stderr == ""
        lines = proc.stdout.strip().splitlines()
        assert len(lines) == 1  # No extra stdout prints on import!
        payload = json.loads(lines[0])
        assert payload["version"] == "2.1.0"
        assert payload["forbidden"] == []
        assert payload["env_unchanged"] is True
        assert payload["has_null_handler"] is True

    def test_conftest_synthetic_helpers_produce_valid_audio_without_pydub(
        self, tmp_path: Path, sample_stereo_wav_file: Path
    ) -> None:
        import soundfile as sf

        from tests.conftest import make_silence_wav, make_speech_envelope_array

        silence_path = make_silence_wav(tmp_path / "silent.wav", duration_s=0.25, sample_rate=24000)
        data, sr = sf.read(str(silence_path), dtype="float32")
        assert sr == 24000
        assert data.shape == (6000,)
        assert float(np.max(np.abs(data))) == 0.0

        stereo, sr_st = sf.read(str(sample_stereo_wav_file), dtype="float32")
        assert sr_st == 44100
        assert stereo.shape == (44100, 2)

        speech = make_speech_envelope_array(duration_s=1.0, sample_rate=24000, rms_dbfs=-20.0)
        assert speech.dtype == np.float32
        assert speech.shape == (24000, 1)
        assert bool(np.all(np.isfinite(speech)))
        measured_dbfs = 20.0 * float(np.log10(np.sqrt(np.mean(speech.astype(np.float64) ** 2))))
        assert abs(measured_dbfs - (-20.0)) < 0.5


class TestJsonSerializationAndPlanModels:
    def test_top_level_exports_include_doctor_and_plan_models(self) -> None:
        for name in (
            "DoctorCheck",
            "DoctorReport",
            "run_diagnostics",
            "SpeakerPlan",
            "TurnPlan",
            "ExecutionPlan",
        ):
            assert hasattr(podgen, name), f"Missing podgen.{name}"
            assert name in podgen.__all__

    def test_existing_models_to_dict_are_strictly_json_safe(self) -> None:
        ch = ChapterMarker(index=0, title="Intro", start_s=0.0, end_s=12.5)
        issue = ValidationIssue(
            severity="warning",
            code="NONVERBAL_SHORT_TURN",
            message="Short nonverbal turn",
            line=4,
            speaker="Alex",
        )
        report = ValidationReport(
            valid=True,
            issues=(issue,),
            speakers=("Alex", "Ben"),
            turn_count=2,
            chapter_count=1,
        )
        err = TurnError(
            turn_index=1,
            line_no=8,
            speaker="Ben",
            error_type="TTSSynthesisError",
            message="synthesis failed",
        )
        ev = ProgressEvent(stage="synthesize", current=1, total=2, message="Turn 1/2")
        res = PipelineResult(
            output_path=Path("/tmp/ep.wav"),
            duration_s=12.5,
            sample_rate=24000,
            channels=1,
            integrated_lufs=float("-inf"),
            true_peak_dbtp=float("nan"),
            chapters=(ch,),
            chapter_files=(Path("/tmp/ep_00_intro.wav"),),
            saved_voice_profiles={"Alex": Path("/tmp/Alex.pt")},
            cache_hits=1,
            cache_misses=1,
            errors=(err,),
            turns=(
                podgen.TurnTiming(
                    turn_index=0,
                    line_no=4,
                    speaker="Alex",
                    text="Hello",
                    start_s=0.0,
                    end_s=2.0,
                    start_frame=0,
                    end_frame=48000,
                ),
            ),
            transcript_files={"vtt": Path("/tmp/ep.vtt")},
            show_notes_path=Path("/tmp/notes.md"),
        )

        for obj in (ch, issue, report, err, ev, res):
            raw = obj.to_dict()
            encoded = json.dumps(raw, allow_nan=False)
            assert isinstance(json.loads(encoded), dict)

        res_dict = res.to_dict()
        assert res_dict["output_path"] == "/tmp/ep.wav"
        assert res_dict["integrated_lufs"] is None
        assert res_dict["true_peak_dbtp"] is None
        assert res_dict["chapter_files"] == ["/tmp/ep_00_intro.wav"]
        assert res_dict["saved_voice_profiles"] == {"Alex": "/tmp/Alex.pt"}
        assert res_dict["transcript_files"] == {"vtt": "/tmp/ep.vtt"}
        assert res_dict["show_notes_path"] == "/tmp/notes.md"
        assert len(res_dict["chapters"]) == 1
        assert len(res_dict["errors"]) == 1
        assert len(res_dict["turns"]) == 1

        report_dict = report.to_dict()
        assert report_dict["valid"] is True
        assert report_dict["speakers"] == ["Alex", "Ben"]
        assert report_dict["issues"][0]["code"] == "NONVERBAL_SHORT_TURN"

    def test_execution_plan_models_frozen_and_json_safe(self) -> None:
        spk = podgen.SpeakerPlan(
            speaker="Alex",
            mode="design",
            preset="host_male",
            voice_id=None,
            lock_voice=True,
            prompt_key="pk_abc",
            prompt_cached=False,
            anchor_tier="tier1",
            anchor_turn_index=0,
        )
        turn = podgen.TurnPlan(
            turn_index=0,
            line_no=3,
            speaker="Alex",
            text_preview="Welcome to the show.",
            language="en",
            speed=1.0,
            turn_key="tk_123",
            cached=False,
            estimated_duration_s=1.6,
        )
        warn = ValidationIssue(severity="warning", code="W1", message="Heads up", line=3)
        plan = podgen.ExecutionPlan(
            provider="fake",
            model="k2-fsa/OmniVoice",
            device="auto",
            dtype="auto",
            output_path=Path("/tmp/out.wav"),
            sample_rate=24000,
            channels=1,
            target_lufs=-19.0,
            use_cache=True,
            cache_dir=Path("/tmp/.podgen_cache"),
            speakers=(spk,),
            turns=(turn,),
            cache_hits=0,
            cache_misses=1,
            estimated_duration_s=1.6,
            chapter_count=1,
            transcript_formats=("vtt", "srt"),
            warnings=(warn,),
        )

        with pytest.raises(dataclasses.FrozenInstanceError):
            plan.provider = "other"  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            spk.prompt_cached = True  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            turn.cached = True  # type: ignore[misc]

        plan_dict = plan.to_dict()
        decoded = json.loads(json.dumps(plan_dict, allow_nan=False))
        assert decoded["provider"] == "fake"
        assert decoded["output_path"] == "/tmp/out.wav"
        assert decoded["cache_dir"] == "/tmp/.podgen_cache"
        assert decoded["transcript_formats"] == ["vtt", "srt"]
        assert decoded["speakers"][0]["anchor_tier"] == "tier1"
        assert decoded["speakers"][0]["anchor_turn_index"] == 0
        assert decoded["turns"][0]["turn_key"] == "tk_123"
        assert decoded["warnings"][0]["code"] == "W1"
