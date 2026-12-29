"""Unit tests for podgen.testing contract kit, ProviderCapabilities, voice mode, and custom plugins."""

from __future__ import annotations

import importlib.metadata
import io
import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner
from numpy.typing import NDArray

import podgen
from podgen.cache import PodgenCache, compute_prompt_key, compute_turn_key
from podgen.cli import cli
from podgen.config import parse_voice_dict, parse_voice_spec
from podgen.exceptions import ConfigurationError, VoiceValidationError
from podgen.models import (
    EpisodeMetadata,
    ParsedScript,
    ScriptTurn,
    SynthesisRequest,
    SynthesizedAudio,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)
from podgen.parser import ScriptParser, export_script_json, script_to_dict
from podgen.pipeline import PipelineConfig, PodcastPipeline
from podgen.testing import assert_provider_contract
from podgen.tts import (
    ENTRY_POINT_GROUP,
    FakeTTSProvider,
    OmniVoiceProvider,
    OpenAICompatTTSProvider,
    ProviderCapabilities,
    ProviderRegistry,
    get_provider_capabilities,
)


class _LegacyNoCapsPlugin:
    """Third-party plugin written against PodGen v2.0 without capabilities()."""

    @property
    def name(self) -> str:
        return "legacy_plugin"

    @property
    def supports_native_speed(self) -> bool:
        return True

    @property
    def sample_rate(self) -> int:
        return 24000

    @classmethod
    def is_available(cls) -> bool:
        return True

    def prepare_voice(
        self,
        speaker: str,
        profile: VoiceProfile,
        *,
        anchor_text: str | None = None,
        anchor_language: str | None = None,
        anchor_seed: int | None = None,
        cached_prompt_path: Path | None = None,
        cached_anchor_audio: tuple[NDArray[np.float32], int] | None = None,
    ) -> VoiceHandle:
        _ = (anchor_text, anchor_language, anchor_seed, cached_prompt_path, cached_anchor_audio)
        return VoiceHandle(
            speaker=speaker,
            provider_name=self.name,
            prompt_key=f"legacy:{speaker}",
            mode=profile.mode,
            payload={"speaker": speaker},
        )

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        _ = (request, voice_handle)
        t = np.arange(4800, dtype=np.float64) / 24000.0
        samples = (0.15 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
        return SynthesizedAudio(samples=samples, sample_rate=24000)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"legacy:{handle.speaker}".encode())

    def list_presets(self) -> dict[str, VoicePreset]:
        return {}

    def close(self) -> None:
        return None


class _CustomStudioPlugin:
    """Commercial-safe third-party plugin with non-OmniVoice presets and .bin prompts."""

    PRESETS: ClassVar[dict[str, VoicePreset]] = {
        "studio_warm": VoicePreset(
            name="studio_warm",
            instruct="warm studio baritone",
            category="neutral",
            description="Warm custom studio preset",
        ),
        "studio_crisp": VoicePreset(
            name="studio_crisp",
            instruct="crisp studio alto",
            category="neutral",
            description="Crisp custom studio preset",
        ),
    }

    def __init__(self, **_: Any) -> None:
        self.synth_requests: list[SynthesisRequest] = []
        self.closed = False

    @property
    def name(self) -> str:
        return "custom_studio"

    @property
    def supports_native_speed(self) -> bool:
        return True

    @property
    def sample_rate(self) -> int:
        return 24000

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def capabilities(cls) -> ProviderCapabilities:
        return ProviderCapabilities(
            commercial_safe=True,
            license_spdx="Apache-2.0",
            supported_modes=frozenset({"design", "voice", "auto"}),
            supports_voice_profiles=True,
            supports_nonverbal_tags=False,
            supports_phonemes=True,
            supports_concurrent_synthesis=True,
            prompt_extension=".bin",
        )

    def cache_fingerprint(self) -> str:
        return "custom_studio:v1"

    def validate_profile(self, profile: VoiceProfile) -> VoiceProfile:
        if profile.instruct is not None and "forbidden_token" in profile.instruct:
            raise VoiceValidationError("Custom studio plugin rejected 'forbidden_token'.")
        return profile

    def prepare_voice(
        self,
        speaker: str,
        profile: VoiceProfile,
        *,
        anchor_text: str | None = None,
        anchor_language: str | None = None,
        anchor_seed: int | None = None,
        cached_prompt_path: Path | None = None,
        cached_anchor_audio: tuple[NDArray[np.float32], int] | None = None,
    ) -> VoiceHandle:
        _ = (anchor_text, anchor_language, anchor_seed, cached_prompt_path, cached_anchor_audio)
        return VoiceHandle(
            speaker=speaker,
            provider_name=self.name,
            prompt_key=f"studio:{speaker}:{profile.preset or profile.voice_id or 'auto'}",
            mode=profile.mode,
            payload=b"STUDIO_BIN_PAYLOAD:" + speaker.encode("utf-8"),
        )

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        _ = voice_handle
        self.synth_requests.append(request)
        t = np.arange(9600, dtype=np.float64) / 24000.0
        freq = 180.0 if request.speaker == "Alex" else 250.0
        samples = (0.18 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return SynthesizedAudio(samples=samples, sample_rate=24000)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = handle.payload if isinstance(handle.payload, bytes) else b"STUDIO"
        path.write_bytes(payload)

    def list_presets(self) -> dict[str, VoicePreset]:
        return dict(self.PRESETS)

    def close(self) -> None:
        self.closed = True


@contextmanager
def _mini_openai_server() -> Iterator[str]:
    t = np.arange(4800, dtype=np.float64) / 24000.0
    mono = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, mono, 24000, format="WAV", subtype="FLOAT")
    wav_bytes = buf.getvalue()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_public_exports_and_provider_capabilities_defaults() -> None:
    for sym in ("ProviderCapabilities", "get_provider_capabilities", "OpenAICompatTTSProvider"):
        assert hasattr(podgen, sym)
        assert sym in podgen.__all__

    omni_caps = get_provider_capabilities(OmniVoiceProvider)
    assert omni_caps.commercial_safe is False
    assert omni_caps.license_spdx == "CC-BY-NC-4.0"
    assert omni_caps.supported_modes == frozenset({"design", "clone", "profile", "auto"})
    assert omni_caps.supports_voice_profiles is True
    assert omni_caps.supports_nonverbal_tags is True
    assert omni_caps.supports_phonemes is True
    assert omni_caps.prompt_extension == ".pt"

    fake_caps = get_provider_capabilities(FakeTTSProvider)
    assert fake_caps.commercial_safe is True
    assert fake_caps.license_spdx == "MIT"
    assert "voice" in fake_caps.supported_modes
    assert fake_caps.supports_concurrent_synthesis is True

    # Backward compatibility: third-party plugin without capabilities() gets safe defaults
    legacy = _LegacyNoCapsPlugin()
    legacy_caps = get_provider_capabilities(legacy)
    assert legacy_caps == ProviderCapabilities()
    assert legacy_caps.commercial_safe is False
    assert legacy_caps.license_spdx == "Unknown"


def test_assert_provider_contract_passes_for_fake_openai_legacy_and_custom_plugin(
    tmp_path: Path,
) -> None:
    # 1. FakeTTSProvider
    assert_provider_contract(FakeTTSProvider(), tmp_path=tmp_path / "fake")
    assert (tmp_path / "fake" / "contract_voice.pt").is_file()

    # Also works with tmp_path=None (uses TemporaryDirectory internally)
    assert_provider_contract(FakeTTSProvider())

    # 2. OpenAICompatTTSProvider (supports_voice_profiles=False)
    with _mini_openai_server() as base_url:
        assert_provider_contract(
            OpenAICompatTTSProvider(base_url=base_url, api_key=""),
            tmp_path=tmp_path / "openai",
        )
        assert not (tmp_path / "openai" / "contract_voice.pt").exists()

    # 3. Legacy plugin without capabilities()
    assert_provider_contract(_LegacyNoCapsPlugin(), tmp_path=tmp_path / "legacy")
    assert (tmp_path / "legacy" / "contract_voice.pt").is_file()

    # 4. Custom studio plugin with custom .bin prompt extension
    studio = _CustomStudioPlugin()
    assert_provider_contract(studio, tmp_path=tmp_path / "studio")
    assert (tmp_path / "studio" / "contract_voice.bin").is_file()
    assert studio.closed is True


def test_assert_provider_contract_rejects_noncompliant_provider() -> None:
    class _BadNameProvider(_LegacyNoCapsPlugin):
        @property
        def name(self) -> str:
            return "UPPERCASE_NAME"

    with pytest.raises(AssertionError, match="lowercase"):
        assert_provider_contract(_BadNameProvider())

    class _BadSampleRateProvider(_LegacyNoCapsPlugin):
        @property
        def sample_rate(self) -> int:
            return 0

    with pytest.raises(AssertionError, match="positive int"):
        assert_provider_contract(_BadSampleRateProvider())


def test_voice_mode_provider_options_parse_and_lossless_json_roundtrip(tmp_path: Path) -> None:
    # VoiceProfile validation for mode="voice" and provider_options
    p_voice = VoiceProfile(
        mode="voice",
        voice_id="alloy",
        provider_options=(("b", "2"), ("a", "1")),
    )
    assert p_voice.voice_id == "alloy"
    assert p_voice.provider_options == (("a", "1"), ("b", "2"))

    # Mapping input normalized to sorted tuple of pairs
    p_map = VoiceProfile(
        mode="voice",
        voice_id="nova",
        provider_options={"z": "last", "a": "first"},  # type: ignore[arg-type]
    )
    assert p_map.provider_options == (("a", "first"), ("z", "last"))

    # Invalid mode="voice" combinations rejected
    with pytest.raises(VoiceValidationError, match="voice_id"):
        VoiceProfile(mode="voice")
    with pytest.raises(VoiceValidationError, match="voice_id"):
        VoiceProfile(mode="voice", voice_id="   ")
    with pytest.raises(VoiceValidationError, match="forbids"):
        VoiceProfile(mode="voice", voice_id="alloy", instruct="male")
    with pytest.raises(VoiceValidationError, match="forbids"):
        VoiceProfile(mode="auto", voice_id="alloy")
    with pytest.raises(VoiceValidationError, match="voice_id"):
        VoiceProfile(mode="design", preset="host_male", voice_id="alloy")

    # parse_voice_spec for voice:<id> and defer_preset_validation
    spk, p_spec = parse_voice_spec("Alex=voice:af_bella")
    assert spk == "Alex"
    assert p_spec == VoiceProfile(mode="voice", voice_id="af_bella")

    with pytest.raises(ConfigurationError, match="Missing voice ID"):
        parse_voice_spec("Alex=voice:")

    # Deferred bare preset accepted only when defer_preset_validation=True & known_presets=None
    _, p_deferred = parse_voice_spec(
        "Alex=studio_warm", known_presets=None, defer_preset_validation=True
    )
    assert p_deferred == VoiceProfile(mode="design", preset="studio_warm")
    with pytest.raises(ConfigurationError):
        parse_voice_spec("Alex=studio_warm")  # default behavior unchanged!

    # parse_voice_dict parses voice_id and provider_options
    p_dict = parse_voice_dict(
        "Alex",
        {
            "mode": "voice",
            "voice_id": "shimmer",
            "provider_options": {"lang_code": "a", "style": "news"},
        },
    )
    assert p_dict.voice_id == "shimmer"
    assert p_dict.provider_options == (("lang_code", "a"), ("style", "news"))

    # Lossless script_to_dict -> export_script_json -> ScriptParser.parse_file round-trip
    original = ParsedScript(
        metadata=EpisodeMetadata(title="Roundtrip Voice Mode"),
        voices={
            "Alex": VoiceProfile(
                mode="voice",
                voice_id="af_heart",
                provider_options=(("pitch", "0"), ("style", "podcast")),
                speed=1.1,
            ),
            "Ben": VoiceProfile(mode="design", preset="studio_warm"),
        },
        items=(
            ScriptTurn(speaker="Alex", text="Testing lossless JSON roundtrip.", line_no=1),
            ScriptTurn(speaker="Ben", text="Custom preset survives roundtrip too.", line_no=2),
        ),
    )
    as_dict = script_to_dict(original)
    assert as_dict["voices"]["Alex"]["voice_id"] == "af_heart"
    assert as_dict["voices"]["Alex"]["provider_options"] == {"pitch": "0", "style": "podcast"}

    json_path = tmp_path / "roundtrip.json"
    export_script_json(original, json_path)
    reloaded = ScriptParser().parse_file(
        json_path,
        validate_assets=False,
        known_presets=None,
        defer_preset_validation=True,
    )
    assert reloaded.voices == original.voices


def test_cache_parameterized_prompt_ext_and_v2_hash_compatibility(tmp_path: Path) -> None:
    # 1. Bit-identical v2.0 hashes when provider_fingerprint is empty
    k_prompt_default = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="design",
        canonical_instruct="male, middle-aged",
        anchor_text="Hello world.",
        anchor_language="en",
        anchor_seed=42,
    )
    k_prompt_empty_fp = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="design",
        canonical_instruct="male, middle-aged",
        anchor_text="Hello world.",
        anchor_language="en",
        anchor_seed=42,
        provider_fingerprint="",
    )
    k_prompt_with_fp = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="design",
        canonical_instruct="male, middle-aged",
        anchor_text="Hello world.",
        anchor_language="en",
        anchor_seed=42,
        provider_fingerprint="custom:ep1",
    )
    assert k_prompt_default == k_prompt_empty_fp
    assert k_prompt_default != k_prompt_with_fp

    k_turn_default = compute_turn_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        prompt_key=k_prompt_default,
        turn_text="Hello world.",
    )
    k_turn_empty_fp = compute_turn_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        prompt_key=k_prompt_default,
        turn_text="Hello world.",
        provider_fingerprint="",
    )
    k_turn_with_fp = compute_turn_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        prompt_key=k_prompt_default,
        turn_text="Hello world.",
        provider_fingerprint="openai_compat:http://localhost:8000/v1",
    )
    assert k_turn_default == k_turn_empty_fp
    assert k_turn_default != k_turn_with_fp

    # 2. Parameterized prompt extension (.bin and .json without sidecar collision)
    cache = PodgenCache(tmp_path / ".podgen_cache")
    studio = _CustomStudioPlugin()
    handle = studio.prepare_voice("Alex", VoiceProfile(mode="design", preset="studio_warm"))

    saved_bin = cache.save_prompt("k_bin", handle, studio)
    assert saved_bin.suffix == ".bin"
    assert cache.get_prompt_path("k_bin", ext=".bin") == saved_bin
    assert cache.get_prompt_path("k_bin", ext=".pt") is None

    saved_json = cache.save_prompt("k_json", handle, studio, ext=".json")
    assert saved_json.suffix == ".json"
    data_path, meta_path = cache.prompt_paths("k_json", ext=".json")
    assert data_path == saved_json
    assert meta_path.name == "k_json.meta.json"
    assert meta_path.is_file()
    assert cache.get_prompt_path("k_json", ext=".json") == saved_json

    st = cache.stats()
    assert st.prompt_entries == 2


def test_custom_third_party_plugin_end_to_end_pipeline_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = tmp_path / "studio_ep.md"
    script.write_text(
        "---\n"
        "title: Third Party Plugin Episode\n"
        "voices:\n"
        "  Alex: studio_warm\n"
        "  Ben:\n"
        "    mode: design\n"
        "    instruct: Free form natural studio voice description\n"
        "---\n"
        "Alex: Welcome [laughter] to [B EY1 S] studio audio!\n"
        "Ben: Custom plugins never trigger OmniVoice closed-vocab errors.\n",
        encoding="utf-8",
    )

    # 1. Pipeline run with injected custom plugin
    plugin = _CustomStudioPlugin()
    cache_dir = tmp_path / ".studio_cache"
    voices_out = tmp_path / "exported_voices"
    out_wav = tmp_path / "studio.wav"

    with caplog.at_level(logging.WARNING, logger="podgen.pipeline"):
        res = PodcastPipeline(plugin).run(
            script,
            PipelineConfig(
                output_path=out_wav,
                cache_dir=cache_dir,
                save_voices_dir=voices_out,
            ),
        )

    assert out_wav.is_file()
    assert res.cache_misses == 2
    assert (voices_out / "Alex.bin").is_file()
    assert (voices_out / "Ben.bin").is_file()
    assert list((cache_dir / "prompts").glob("*.bin"))
    # Selective bracket stripping: nonverbal [laughter] stripped, CMU phoneme [B EY1 S] preserved!
    assert plugin.synth_requests[0].text == "Welcome to [B EY1 S] studio audio!"
    assert "stripped unsupported tags" in caplog.text

    # Custom validate_profile() hook is invoked
    with pytest.raises(VoiceValidationError, match="forbidden_token"):
        PodcastPipeline(_CustomStudioPlugin()).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "bad.wav",
                no_cache=True,
                voices={"Alex": VoiceProfile(mode="design", instruct="forbidden_token")},
            ),
        )

    # 2. CLI `validate` and `generate` via entry point discovery!
    class _FakeEP:
        def __init__(self, name: str, cls: type[Any]) -> None:
            self.name = name
            self._cls = cls

        def load(self) -> type[Any]:
            return self._cls

    def _fake_entry_points(*, group: str = "") -> list[_FakeEP]:
        if group == ENTRY_POINT_GROUP:
            return [_FakeEP("custom_studio", _CustomStudioPlugin)]
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)
    assert "custom_studio" in ProviderRegistry().list_names()

    runner = CliRunner()
    res_val = runner.invoke(
        cli,
        ["validate", str(script), "--provider", "custom_studio", "--voice", "Ben=studio_crisp"],
    )
    assert res_val.exit_code == 0, res_val.output

    # Invalid preset for custom_studio fails validate
    res_val_bad = runner.invoke(
        cli,
        ["validate", str(script), "--provider", "custom_studio", "--voice", "Alex=host_male"],
    )
    assert res_val_bad.exit_code == 1
    assert "Unknown voice preset" in res_val_bad.output

    cli_out = tmp_path / "cli_studio.wav"
    res_gen = runner.invoke(
        cli,
        [
            "generate",
            str(script),
            "--provider",
            "custom_studio",
            "--voice",
            "Ben=studio_crisp",
            "--no-cache",
            "-o",
            str(cli_out),
        ],
    )
    assert res_gen.exit_code == 0, res_gen.output
    assert cli_out.is_file()

    # `podgen voices --json` lists entry-point plugin's commercial/license capabilities
    res_voices = runner.invoke(cli, ["voices", "--json"])
    assert res_voices.exit_code == 0, res_voices.output
    v_payload = json.loads(res_voices.output)
    assert v_payload["provider_capabilities"]["custom_studio"]["commercial_safe"] is True
    assert v_payload["provider_capabilities"]["custom_studio"]["license_spdx"] == "Apache-2.0"
    assert v_payload["provider_capabilities"]["custom_studio"]["prompt_extension"] == ".bin"
