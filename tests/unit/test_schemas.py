"""Unit tests for Draft 2020-12 JSON Schema generation and packaging/distribution assets."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from podgen.audio.loudness import LoudnessMetrics
from podgen.audio.mastering import LimiterStats
from podgen.audio.qc import QC_PROFILES, AudioQCReport, QCCheckResult
from podgen.exceptions import ConfigurationError
from podgen.models import (
    ChapterItem,
    ChapterMarker,
    EpisodeMetadata,
    ParsedScript,
    PauseItem,
    PipelineResult,
    ScriptTurn,
    SfxItem,
    SfxMode,
    TurnError,
    TurnTiming,
    VoiceMode,
    VoiceProfile,
)
from podgen.parser import script_to_dict
from podgen.schemas import SUPPORTED_SCHEMA_TARGETS, export_schema, generate_schema
from podgen.transcripts import SUPPORTED_TRANSCRIPT_FORMATS
from podgen.tts.openai_compat import OPENAI_VOICE_PRESETS
from podgen.tts.voice_design import CLOSED_VOCAB_CATEGORIES, VOICE_PRESETS

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "podgen"
WORKFLOW_RELEASE_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    assert ref.startswith("#/"), f"Unsupported $ref: {ref}"
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    assert isinstance(node, dict)
    return node


def _check_json_type(instance: Any, expected: str) -> bool:
    if expected == "null":
        return instance is None
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "object":
        return isinstance(instance, dict)
    raise AssertionError(f"Unsupported JSON Schema type: {expected}")


def _matches_schema(instance: Any, schema: dict[str, Any], root: dict[str, Any]) -> bool:
    """Minimal Draft 2020-12 subset evaluator for validating PodGen schemas with zero extra deps."""
    if "$ref" in schema and not _matches_schema(instance, _resolve_ref(schema["$ref"], root), root):
        return False

    if "const" in schema and (
        instance != schema["const"] or type(instance) is not type(schema["const"])
    ):
        return False

    if "enum" in schema and not any(
        instance == cand and type(instance) is type(cand) for cand in schema["enum"]
    ):
        return False

    if "type" in schema:
        allowed = [schema["type"]] if isinstance(schema["type"], str) else list(schema["type"])
        if not any(_check_json_type(instance, t) for t in allowed):
            return False

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            return False
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            return False

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            return False
        if "maximum" in schema and instance > schema["maximum"]:
            return False
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            return False

    if isinstance(instance, list) and "items" in schema:
        item_schema = schema["items"]
        if not all(_matches_schema(el, item_schema, root) for el in instance):
            return False

    if isinstance(instance, dict):
        for req_key in schema.get("required", ()):
            if req_key not in instance:
                return False
        if "propertyNames" in schema:
            pn_schema = schema["propertyNames"]
            if not all(_matches_schema(k, pn_schema, root) for k in instance):
                return False
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                if not _matches_schema(v, props[k], root):
                    return False
            elif addl is False or (isinstance(addl, dict) and not _matches_schema(v, addl, root)):
                return False

    if "anyOf" in schema and not any(
        _matches_schema(instance, sub, root) for sub in schema["anyOf"]
    ):
        return False

    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if _matches_schema(instance, sub, root))
        if matches != 1:
            return False

    if "allOf" in schema and not all(
        _matches_schema(instance, sub, root) for sub in schema["allOf"]
    ):
        return False

    return not (
        "if" in schema
        and _matches_schema(instance, schema["if"], root)
        and "then" in schema
        and not _matches_schema(instance, schema["then"], root)
    )


class TestSchemaGeneration:
    """Validate Draft 2020-12 headers, target normalization, and error handling."""

    def test_supported_targets_constant(self) -> None:
        assert isinstance(SUPPORTED_SCHEMA_TARGETS, frozenset)
        assert set(SUPPORTED_SCHEMA_TARGETS) == {"script", "voices", "result", "lexicon"}

    @pytest.mark.parametrize("target", sorted(SUPPORTED_SCHEMA_TARGETS))
    def test_draft_2020_12_envelope(self, target: str) -> None:
        schema = generate_schema(target)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert (
            schema["$id"] == f"https://github.com/sandeepkv93/podgen/schemas/{target}.schema.json"
        )
        assert isinstance(schema["title"], str) and schema["title"].strip()
        assert isinstance(schema["description"], str) and schema["description"].strip()
        assert schema["type"] == "object"
        # Round-trip JSON serializability check
        encoded = json.dumps(schema, ensure_ascii=False)
        assert json.loads(encoded) == schema

    @pytest.mark.parametrize(
        ("raw", "canonical"),
        [
            ("  SCRIPT  ", "script"),
            ("Voices", "voices"),
            ("\tResult\n", "result"),
            ("LEXICON", "lexicon"),
        ],
    )
    def test_target_normalization_case_insensitive(self, raw: str, canonical: str) -> None:
        assert generate_schema(raw) == generate_schema(canonical)

    @pytest.mark.parametrize("bad_target", ["", "   ", "unknown", "config", "audio"])
    def test_invalid_target_raises_configuration_error(self, bad_target: str) -> None:
        with pytest.raises(ConfigurationError, match="Unsupported schema target"):
            generate_schema(bad_target)

    def test_non_string_target_raises_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="must be a string"):
            generate_schema(123)  # type: ignore[arg-type]


class TestExportSchema:
    """Validate JSON serialization and atomic file output."""

    def test_export_schema_returns_formatted_json_with_trailing_newline(self) -> None:
        payload = export_schema("script")
        assert payload.endswith("\n")
        assert not payload.endswith("\n\n")
        assert json.loads(payload) == generate_schema("script")

    def test_export_schema_writes_atomically_and_creates_parents(self, tmp_path: Path) -> None:
        target_path = tmp_path / "nested" / "schemas" / "voices.schema.json"
        payload = export_schema("voices", target_path)

        assert target_path.is_file()
        assert target_path.read_text(encoding="utf-8") == payload
        assert json.loads(target_path.read_text(encoding="utf-8")) == generate_schema("voices")

        # Verify no leftover atomic temp files remain in the output directory.
        leftovers = list(target_path.parent.glob(".tmp_*"))
        assert leftovers == []

        # Verify clean atomic overwrite on second write.
        payload2 = export_schema("lexicon", target_path)
        assert target_path.read_text(encoding="utf-8") == payload2
        assert list(target_path.parent.glob(".tmp_*")) == []

    def test_export_schema_rejects_empty_output_path(self) -> None:
        with pytest.raises(ConfigurationError, match="output_path"):
            export_schema("script", "   ")


class TestScriptAndVoicesSchemaSync:
    """Dynamic sync checks between schemas and live codebase models/constants."""

    @pytest.mark.parametrize("target", ["script", "voices"])
    def test_all_17_voice_presets_and_modes_in_sync(self, target: str) -> None:
        schema = generate_schema(target)
        defs = schema["$defs"]

        voice_preset_branches = defs["voicePreset"]["anyOf"]
        enum_branches = [b["enum"] for b in voice_preset_branches if "enum" in b]
        assert list(VOICE_PRESETS.keys()) in enum_branches
        assert len(VOICE_PRESETS) == 17
        assert list(OPENAI_VOICE_PRESETS.keys()) in enum_branches
        assert any(
            b.get("type") == "string" and b.get("minLength") == 1 and "enum" not in b
            for b in voice_preset_branches
        )

        voice_profile = defs["voiceProfile"]
        props = voice_profile["properties"]
        assert props["mode"]["enum"] == list(get_args(VoiceMode))
        assert set(props.keys()) == {
            "mode",
            "preset",
            "instruct",
            "ref_audio",
            "ref_text",
            "profile_path",
            "voice_id",
            "provider_options",
            "language",
            "speed",
            "seed",
            "lock_voice",
            "denoise",
        }
        assert props["speed"]["minimum"] == 0.25
        assert props["speed"]["maximum"] == 4.0
        assert props["seed"]["minimum"] == 0
        assert voice_profile["additionalProperties"] is False

        # Every closed-vocabulary token (EN and ZH) appears in the instruct description.
        instruct_desc = props["instruct"]["description"]
        for category, langs in CLOSED_VOCAB_CATEGORIES.items():
            assert category in instruct_desc
            for token in (*langs["en"], *langs["zh"]):
                assert token in instruct_desc

    @pytest.mark.parametrize("target", ["script", "voices"])
    def test_provider_specific_presets_and_invalid_presets_validation(self, target: str) -> None:
        schema = generate_schema(target)

        def _wrap(voices_map: dict[str, Any]) -> dict[str, Any]:
            if target == "script":
                return {
                    "voices": voices_map,
                    "items": [{"type": "turn", "speaker": "Alex", "text": "Hello."}],
                }
            return {"voices": voices_map}

        # Valid OmniVoice, OpenAI-compatible, and custom provider preset assignments (structured & shorthand).
        valid_voices: dict[str, Any] = {
            "Alex": {"mode": "design", "preset": "host_male"},
            "Ben": {"mode": "design", "preset": "coral"},
            "Cara": {"mode": "design", "preset": "my_custom_plugin_preset"},
            "Dan": "coral",
            "Eve": "my_custom_plugin_preset",
            "Fay": {"mode": "voice", "voice_id": "nova"},
            "Gus": {"mode": "design", "instruct": "Speak calmly and clearly."},
            "Hal": "auto",
        }
        assert _matches_schema(_wrap(valid_voices), schema, schema)
        if target == "voices":
            assert _matches_schema(valid_voices, schema, schema)

        # Serialized script_to_dict() with OpenAI preset validates cleanly against script schema.
        if target == "script":
            parsed = ParsedScript(
                metadata=EpisodeMetadata(title="OpenAI Demo"),
                voices={
                    "Alex": VoiceProfile(mode="design", preset="coral"),
                    "Ben": VoiceProfile(mode="voice", voice_id="nova"),
                    "Cara": VoiceProfile(mode="design", preset="studio_custom_v1"),
                },
                items=(ScriptTurn(speaker="Alex", text="Hello world.", line_no=1),),
            )
            assert _matches_schema(script_to_dict(parsed), schema, schema)

        # Invalid structured presets (empty string, whitespace-only, non-string) must be rejected.
        for bad_preset in ("", "   ", 123, True, ["coral"], {"name": "coral"}):
            bad_doc = _wrap({"Alex": {"mode": "design", "preset": bad_preset}})
            assert not _matches_schema(bad_doc, schema, schema), (
                f"Expected invalid preset {bad_preset!r} to be rejected by {target} schema"
            )

        # Invalid shorthand voice specs (empty string, whitespace-only, non-string) must be rejected.
        for bad_spec in ("", "   ", 123, True, ["coral"]):
            bad_doc = _wrap({"Alex": bad_spec})
            assert not _matches_schema(bad_doc, schema, schema), (
                f"Expected invalid voice spec {bad_spec!r} to be rejected by {target} schema"
            )

    def test_script_schema_matches_metadata_and_items_contract(self) -> None:
        schema = generate_schema("script")
        assert set(schema["properties"].keys()) == {"metadata", "voices", "items"}
        assert schema["required"] == ["items"]
        assert schema["additionalProperties"] is False

        defs = schema["$defs"]
        meta_props = defs["episodeMetadata"]["properties"]
        expected_meta = {
            "title",
            "show",
            "author",
            "description",
            "language",
            "date",
            "intro_music",
            "outro_music",
            "background_music",
            "target_lufs",
            "speed",
            "pause_scale",
            "denoise",
            "pronunciations",
        }
        assert set(meta_props.keys()) == expected_meta
        assert meta_props["target_lufs"]["minimum"] == -30.0
        assert meta_props["target_lufs"]["maximum"] == -6.0
        assert meta_props["speed"]["minimum"] == 0.25
        assert meta_props["speed"]["maximum"] == 4.0
        assert meta_props["pause_scale"]["minimum"] == 0.0
        assert meta_props["pause_scale"]["maximum"] == 10.0

        # Discriminated script items: chapter, turn (with optional seed), pause, sfx.
        chapter = defs["chapterItem"]
        assert chapter["properties"]["type"]["const"] == "chapter"
        assert chapter["required"] == ["type", "title"]

        turn = defs["turnItem"]
        assert turn["properties"]["type"]["const"] == "turn"
        assert turn["required"] == ["type", "speaker", "text"]
        assert "seed" in turn["properties"]
        assert turn["properties"]["seed"]["minimum"] == 0
        assert turn["properties"]["speed"]["minimum"] == 0.25
        assert turn["properties"]["speed"]["maximum"] == 4.0

        pause = defs["pauseItem"]
        assert pause["properties"]["type"]["const"] == "pause"
        assert pause["properties"]["duration_s"]["exclusiveMinimum"] == 0.0
        assert pause["properties"]["duration_s"]["maximum"] == 30.0

        sfx = defs["sfxItem"]
        assert sfx["properties"]["type"]["const"] == "sfx"
        assert sfx["properties"]["gain_db"]["minimum"] == -60.0
        assert sfx["properties"]["gain_db"]["maximum"] == 12.0
        assert sfx["properties"]["mode"]["enum"] == list(get_args(SfxMode))

        # Verify lossless script_to_dict() output keys are subsets of the schema properties.
        parsed = ParsedScript(
            metadata=EpisodeMetadata(title="Demo", target_lufs=-16.0, speed=1.0, pause_scale=1.0),
            voices={"Alex": VoiceProfile(mode="design", preset="host_male")},
            items=(
                ChapterItem(title="Intro", line_no=1),
                ScriptTurn(speaker="Alex", text="Hello world.", line_no=2),
                PauseItem(duration_s=0.5, line_no=3),
                SfxItem(path=Path("ding.wav"), gain_db=-6.0, mode="insert", line_no=4),
            ),
        )
        exported = script_to_dict(parsed)
        assert set(exported.keys()) == set(schema["properties"].keys())
        assert set(exported["metadata"].keys()) <= set(meta_props.keys())
        assert set(exported["voices"]["Alex"].keys()) == set(
            defs["voiceProfile"]["properties"].keys()
        )

    def test_voices_schema_supports_wrapper_and_flat_map(self) -> None:
        schema = generate_schema("voices")
        branches = schema["anyOf"]
        assert len(branches) == 2
        wrapper_branch = next(b for b in branches if "properties" in b)
        flat_branch = next(b for b in branches if "$ref" in b)
        assert wrapper_branch["required"] == ["voices"]
        assert wrapper_branch["properties"]["voices"] == {"$ref": "#/$defs/voiceMap"}
        assert flat_branch == {"$ref": "#/$defs/voiceMap"}
        assert "voiceSpecString" in schema["$defs"]
        assert "voiceProfile" in schema["$defs"]

    def test_lexicon_schema_supports_wrapper_and_flat_map(self) -> None:
        schema = generate_schema("lexicon")
        branches = schema["oneOf"]
        assert len(branches) == 2
        wrapper_branch = next(b for b in branches if "properties" in b)
        flat_branch = next(b for b in branches if "$ref" in b)
        assert wrapper_branch["required"] == ["pronunciations"]
        assert wrapper_branch["properties"]["pronunciations"] == {
            "$ref": "#/$defs/pronunciationMap"
        }
        assert flat_branch == {"$ref": "#/$defs/pronunciationMap"}
        pron_map = schema["$defs"]["pronunciationMap"]
        assert pron_map["additionalProperties"] == {"type": "string", "minLength": 1}


class TestResultSchemaSync:
    """Dynamic sync checks between result schema and PipelineResult.to_dict()."""

    def test_result_schema_matches_pipeline_result_to_dict_keys(self) -> None:
        schema = generate_schema("result")
        defs = schema["$defs"]

        metrics = LoudnessMetrics(
            integrated_lufs=-16.0,
            loudness_range_lu=5.0,
            max_short_term_lufs=-14.0,
            max_momentary_lufs=-12.0,
            true_peak_dbtp=-1.5,
            dc_offset=0.0001,
            crest_factor_db=10.0,
        )
        limiter = LimiterStats(
            true_peak_dbtp=-1.5,
            max_gain_reduction_db=1.2,
            mean_gain_reduction_db=0.2,
        )
        check = QCCheckResult(name="integrated_lufs", passed=True, detail="-16.00 LUFS")
        qc_report = AudioQCReport(
            profile="apple_podcasts",
            passed=True,
            metrics=metrics,
            limiter=limiter,
            speaker_lufs={"Alex": -16.0},
            checks=(check,),
        )
        chapter = ChapterMarker(index=0, title="Intro", start_s=0.0, end_s=5.0)
        turn = TurnTiming(
            turn_index=0,
            line_no=1,
            speaker="Alex",
            text="Hello",
            start_s=0.0,
            end_s=2.0,
            start_frame=0,
            end_frame=48000,
        )
        turn_err = TurnError(
            turn_index=1,
            line_no=2,
            speaker="Ben",
            error_type="TTSSynthesisError",
            message="simulated",
        )
        result = PipelineResult(
            output_path=Path("episode.wav"),
            duration_s=5.0,
            sample_rate=24000,
            channels=1,
            integrated_lufs=-16.0,
            true_peak_dbtp=-1.5,
            chapters=(chapter,),
            chapter_files=(Path("01_intro.wav"),),
            saved_voice_profiles={"Alex": Path("alex.pt")},
            cache_hits=1,
            cache_misses=1,
            errors=(turn_err,),
            turns=(turn,),
            transcript_files={"vtt": Path("episode.vtt")},
            show_notes_path=Path("episode.md"),
            qc_report=qc_report,
            qc_report_path=Path("episode.qc.json"),
        )

        payload = result.to_dict()
        assert set(schema["properties"].keys()) == set(payload.keys())
        assert set(schema["required"]) == set(payload.keys())
        assert schema["additionalProperties"] is False

        # Nested object key parity
        assert set(defs["chapterMarker"]["properties"].keys()) == set(chapter.to_dict().keys())
        assert set(defs["turnTiming"]["properties"].keys()) == set(turn.to_dict().keys())
        assert set(defs["turnError"]["properties"].keys()) == set(turn_err.to_dict().keys())
        assert set(defs["audioQCReport"]["properties"].keys()) == set(qc_report.to_dict().keys())
        assert set(defs["loudnessMetrics"]["properties"].keys()) == set(metrics.to_dict().keys())
        assert set(defs["limiterStats"]["properties"].keys()) == set(limiter.to_dict().keys())
        assert set(defs["qcCheckResult"]["properties"].keys()) == set(check.to_dict().keys())

        # Dynamic enum sync
        assert schema["properties"]["transcript_files"]["propertyNames"]["enum"] == sorted(
            SUPPORTED_TRANSCRIPT_FORMATS
        )
        assert defs["qcProfileName"]["enum"] == sorted(QC_PROFILES.keys())


class TestPackagingAndDistribution:
    """Verify PEP 561 marker, python -m podgen entry point, version bump, and release workflow."""

    def test_py_typed_marker_exists(self) -> None:
        py_typed = PKG_ROOT / "py.typed"
        assert py_typed.is_file()

    def test_python_m_podgen_version_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "podgen", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "podgen" in proc.stdout.lower()

    def test_schemas_module_import_purity(self) -> None:
        code = (
            "import sys; import podgen.schemas; "
            "forbidden = ('torch', 'omnivoice', 'tn', 'click', 'dotenv'); "
            "leaked = [m for m in forbidden if m in sys.modules]; "
            "assert not leaked, f'leaked: {leaked}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_pyproject_version_and_zero_new_runtime_dependencies(self) -> None:
        raw = PYPROJECT_PATH.read_text(encoding="utf-8")
        if sys.version_info >= (3, 11):
            import tomllib

            data: dict[str, Any] = tomllib.loads(raw)
            project = data["project"]
            version = project["version"]
            deps = list(project["dependencies"])
        else:  # pragma: no cover
            version_match = re.search(r'^version\s*=\s*"([^"]+)"', raw, re.MULTILINE)
            assert version_match is not None
            version = version_match.group(1)
            deps_match = re.search(r"dependencies\s*=\s*\[([^\]]*)\]", raw, re.DOTALL)
            assert deps_match is not None
            deps = re.findall(r'"([^"]+)"', deps_match.group(1))

        assert version == "2.2.0"
        dep_names = {
            dep.split(">=")[0].split("<")[0].split("==")[0].strip().lower() for dep in deps
        }
        assert dep_names == {
            "click",
            "numpy",
            "scipy",
            "soundfile",
            "pyyaml",
            "python-dotenv",
        }

    def test_release_workflow_parses_as_valid_yaml(self) -> None:
        assert WORKFLOW_RELEASE_PATH.is_file()
        parsed = yaml.safe_load(WORKFLOW_RELEASE_PATH.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        # Note: PyYAML 1.1 parses unquoted `on:` as boolean True.
        triggers = parsed.get("on", parsed.get(True))
        assert isinstance(triggers, dict)
        assert "workflow_dispatch" in triggers
        assert triggers["push"]["tags"] == ["v*"]

        jobs = parsed["jobs"]
        assert {"build-and-verify", "publish-pypi", "github-release"} <= set(jobs.keys())

        pypi_job = jobs["publish-pypi"]
        assert pypi_job["needs"] == "build-and-verify"
        assert pypi_job["environment"] == "pypi"
        assert pypi_job["permissions"] == {"id-token": "write"}
        assert "refs/tags/v" in pypi_job["if"]
        assert any(
            step.get("uses") == "pypa/gh-action-pypi-publish@release/v1"
            for step in pypi_job["steps"]
        )

        gh_job = jobs["github-release"]
        assert gh_job["needs"] == "build-and-verify"
        assert gh_job["permissions"] == {"contents": "write"}
        assert "refs/tags/v" in gh_job["if"]
        assert any(
            step.get("uses") == "softprops/action-gh-release@v2"
            and step.get("with", {}).get("generate_release_notes") is True
            for step in gh_job["steps"]
        )
