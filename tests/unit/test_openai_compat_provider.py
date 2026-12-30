"""Unit tests for the zero-dependency OpenAICompatTTSProvider using a local HTTP mock server."""

from __future__ import annotations

import io
import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

import podgen
from podgen.cli import cli
from podgen.exceptions import ConfigurationError, TTSSynthesisError, VoiceValidationError
from podgen.models import SynthesisRequest, VoiceProfile
from podgen.pipeline import PipelineConfig, PodcastPipeline
from podgen.tts import (
    OPENAI_AUTO_VOICES,
    OPENAI_VOICE_PRESETS,
    OpenAICompatTTSProvider,
    ProviderRegistry,
    TTSProvider,
    get_provider_capabilities,
)


def _make_wav_bytes(
    *,
    freq_hz: float = 220.0,
    duration_s: float = 0.4,
    sample_rate: int = 24000,
    channels: int = 1,
) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float64) / float(sample_rate)
    mono = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    data = mono if channels == 1 else np.stack([mono, mono * 0.8], axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="FLOAT")
    return buf.getvalue()


@contextmanager
def _mock_openai_tts_server(
    *,
    status_code: int = 200,
    error_body: bytes = b'{"error":{"message":"unauthorized"}}',
    channels: int = 1,
    sample_rate: int = 24000,
    raw_override: bytes | None = None,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests_log: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            parsed_body = json.loads(raw_body.decode("utf-8"))
            with lock:
                requests_log.append(
                    {
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "content_type": self.headers.get("Content-Type"),
                        "body": parsed_body,
                    }
                )

            if status_code != 200:
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(error_body)))
                self.end_headers()
                self.wfile.write(error_body)
                return

            if raw_override is not None:
                payload = raw_override
            else:
                # Vary pitch slightly per voice so speakers are acoustically distinct.
                voice_name = str(parsed_body.get("voice", "alloy"))
                freq = 160.0 + (sum(ord(ch) for ch in voice_name) % 120)
                payload = _make_wav_bytes(
                    freq_hz=freq,
                    duration_s=0.4,
                    sample_rate=sample_rate,
                    channels=channels,
                )

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", requests_log
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_openai_provider_registration_capabilities_and_env_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hasattr(podgen, "OpenAICompatTTSProvider")
    assert "OpenAICompatTTSProvider" in podgen.__all__

    reg = ProviderRegistry(load_entry_points=False)
    assert reg.get("openai") is OpenAICompatTTSProvider
    assert reg.get("openai_compat") is OpenAICompatTTSProvider
    assert OpenAICompatTTSProvider.is_available() is True

    monkeypatch.setenv("PODGEN_OPENAI_BASE_URL", "http://localhost:8880/v1/")
    monkeypatch.setenv("PODGEN_OPENAI_API_KEY", "sk-test-env")
    monkeypatch.setenv("PODGEN_MODEL", "tts-1-hd")

    prov = OpenAICompatTTSProvider()
    assert isinstance(prov, TTSProvider)
    assert prov.name == "openai"
    assert prov.supports_native_speed is True
    assert prov.sample_rate == 24000
    assert prov.base_url == "http://localhost:8880/v1"
    assert prov.model_id == "tts-1-hd"
    assert prov.cache_fingerprint() == "openai_compat:http://localhost:8880/v1"
    assert set(prov.list_presets()) == set(OPENAI_VOICE_PRESETS)

    caps = get_provider_capabilities(prov)
    assert caps.commercial_safe is True
    assert caps.license_spdx == "MIT"
    assert caps.supported_modes == frozenset({"voice", "design", "auto"})
    assert caps.supports_voice_profiles is False
    assert caps.supports_nonverbal_tags is False
    assert caps.supports_phonemes is False
    assert caps.supports_concurrent_synthesis is True

    # Default OmniVoice PODGEN_MODEL is ignored in favor of OpenAI default model.
    monkeypatch.setenv("PODGEN_MODEL", "k2-fsa/OmniVoice")
    prov_default = OpenAICompatTTSProvider()
    assert prov_default.model_id == "gpt-4o-mini-tts"

    # Invalid configuration rejected cleanly.
    with pytest.raises(ConfigurationError, match="http://"):
        OpenAICompatTTSProvider(base_url="ftp://bad.example.com")
    with pytest.raises(ConfigurationError, match="timeout_s"):
        OpenAICompatTTSProvider(timeout_s=0.0)


def test_openai_provider_modes_auto_cycle_instructions_headers_and_stereo_downmix(
    tmp_path: Path,
) -> None:
    with _mock_openai_tts_server(channels=2, sample_rate=22050) as (base_url, reqs):
        prov = OpenAICompatTTSProvider(
            base_url=base_url,
            api_key="sk-secret-token",
            model_id="gpt-4o-mini-tts",
        )

        # 1. mode="voice" with explicit voice_id + provider_options
        p_voice = VoiceProfile(
            mode="voice",
            voice_id="custom_kokoro_voice",
            provider_options=(("lang_code", "a"),),
        )
        h_voice = prov.prepare_voice("Alex", p_voice)
        audio = prov.synthesize(
            SynthesisRequest(
                text="Hello from voice mode.", speaker="Alex", profile=p_voice, speed=1.25
            ),
            h_voice,
        )
        assert audio.sample_rate == 22050
        assert audio.samples.ndim == 1
        assert audio.samples.dtype == np.float32
        assert audio.samples.size > 0
        assert prov.sample_rate == 22050
        assert reqs[-1]["path"] == "/v1/audio/speech"
        assert reqs[-1]["authorization"] == "Bearer sk-secret-token"
        assert reqs[-1]["body"] == {
            "model": "gpt-4o-mini-tts",
            "input": "Hello from voice mode.",
            "voice": "custom_kokoro_voice",
            "response_format": "wav",
            "speed": 1.25,
            "lang_code": "a",
        }

        # 2. mode="design" with OpenAI preset
        p_preset = VoiceProfile(mode="design", preset="coral")
        h_preset = prov.prepare_voice("Ben", p_preset)
        prov.synthesize(
            SynthesisRequest(text="Hello from coral preset.", speaker="Ben", profile=p_preset),
            h_preset,
        )
        assert reqs[-1]["body"]["voice"] == "coral"
        assert "instructions" not in reqs[-1]["body"]

        # 3. mode="design" with free-form natural language instruct -> sent as 'instructions'
        p_inst = VoiceProfile(
            mode="design",
            instruct="Speak warmly and enthusiastically like a morning radio host.",
            provider_options=(("voice", "sage"),),
        )
        h_inst = prov.prepare_voice("Cara", p_inst)
        prov.synthesize(
            SynthesisRequest(text="Good morning listeners!", speaker="Cara", profile=p_inst),
            h_inst,
        )
        assert reqs[-1]["body"]["voice"] == "sage"
        assert (
            reqs[-1]["body"]["instructions"]
            == "Speak warmly and enthusiastically like a morning radio host."
        )

        # 4. mode="auto" cycles OPENAI_AUTO_VOICES across 7 speakers and stays stable per speaker
        assigned: list[str] = []
        for idx in range(7):
            spk = f"Speaker{idx}"
            h_auto = prov.prepare_voice(spk, VoiceProfile(mode="auto"))
            assigned.append(h_auto.payload["voice"])
        assert assigned == [*OPENAI_AUTO_VOICES, OPENAI_AUTO_VOICES[0]]
        # Same speaker gets same voice again
        assert prov.prepare_voice("Speaker1", VoiceProfile(mode="auto")).payload["voice"] == "echo"

        # 5. Unsupported modes, unknown preset, and save_voice_handle raise clear errors
        with pytest.raises(VoiceValidationError, match="does not support voice mode"):
            prov.prepare_voice("Alex", VoiceProfile(mode="clone", ref_audio=tmp_path / "ref.wav"))
        with pytest.raises(VoiceValidationError, match="does not support voice mode"):
            prov.prepare_voice("Alex", VoiceProfile(mode="profile", profile_path=tmp_path / "a.pt"))
        with pytest.raises(VoiceValidationError, match="Unknown voice preset"):
            prov.prepare_voice("Alex", VoiceProfile(mode="design", preset="host_male"))
        with pytest.raises(ConfigurationError, match="supports_voice_profiles=False"):
            prov.save_voice_handle(h_voice, tmp_path / "out.pt")

        # 6. Empty api_key omits Authorization header cleanly (local OpenAI-compat servers)
        prov_no_key = OpenAICompatTTSProvider(base_url=base_url, api_key="")
        prov_no_key.synthesize(
            SynthesisRequest(text="No auth header test.", speaker="Alex", profile=p_preset)
        )
        assert reqs[-1]["authorization"] is None


def test_openai_provider_http_and_decode_errors() -> None:
    with _mock_openai_tts_server(status_code=401) as (base_url, _):
        prov = OpenAICompatTTSProvider(base_url=base_url, api_key="bad-key")
        req = SynthesisRequest(
            text="Will fail with 401.",
            speaker="Alex",
            profile=VoiceProfile(mode="voice", voice_id="alloy"),
        )
        with pytest.raises(TTSSynthesisError, match="HTTP 401"):
            prov.synthesize(req)

    with _mock_openai_tts_server(raw_override=b"") as (base_url, _):
        prov = OpenAICompatTTSProvider(base_url=base_url, api_key="")
        req = SynthesisRequest(
            text="Empty body.",
            speaker="Alex",
            profile=VoiceProfile(mode="voice", voice_id="alloy"),
        )
        with pytest.raises(TTSSynthesisError, match="empty"):
            prov.synthesize(req)


def test_openai_provider_pipeline_bracket_stripping_caching_and_fingerprint(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    script = tmp_path / "ep.md"
    script.write_text(
        "---\n"
        "title: OpenAI Pipeline Test\n"
        "voices:\n"
        "  Alex: voice:nova\n"
        "  Ben: coral\n"
        "  Cara:\n"
        "    mode: design\n"
        "    instruct: Speak calmly and clearly.\n"
        "---\n"
        "Alex: Hello [laughter] everyone, welcome to the [B EY1 S] show!\n"
        "Ben: Great to be here for this zero dependency demo.\n"
        "Cara: Natural language instructions work without OmniVoice vocab errors.\n"
        "Dan: Unmapped speaker uses automatic OpenAI voice cycling.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".podgen_cache"

    with _mock_openai_tts_server() as (base_url_1, reqs_1):
        prov_1 = OpenAICompatTTSProvider(base_url=base_url_1, api_key="k1")
        out_1 = tmp_path / "out1.wav"
        with caplog.at_level(logging.WARNING, logger="podgen.pipeline"):
            res_1 = PodcastPipeline(prov_1).run(
                script,
                PipelineConfig(output_path=out_1, cache_dir=cache_dir),
            )
        assert out_1.is_file()
        assert res_1.cache_hits == 0
        assert res_1.cache_misses == 4
        assert len(reqs_1) == 4
        # Bracket tags stripped from SynthesisRequest.text for unsupported provider
        assert reqs_1[0]["body"]["input"] == "Hello everyone, welcome to the show!"
        assert reqs_1[0]["body"]["voice"] == "nova"
        assert reqs_1[1]["body"]["voice"] == "coral"
        assert reqs_1[2]["body"]["instructions"] == "Speak calmly and clearly."
        assert reqs_1[3]["body"]["voice"] == "alloy"
        assert "stripped unsupported tags" in caplog.text
        # No .pt prompt files written because supports_voice_profiles=False
        assert not (cache_dir / "prompts").exists()

        # Run 2 with same base_url hits turn cache completely (0 HTTP requests!)
        out_2 = tmp_path / "out2.wav"
        res_2 = PodcastPipeline(OpenAICompatTTSProvider(base_url=base_url_1, api_key="k1")).run(
            script,
            PipelineConfig(output_path=out_2, cache_dir=cache_dir),
        )
        assert res_2.cache_hits == 4
        assert res_2.cache_misses == 0
        assert len(reqs_1) == 4

        # save_voices_dir gated cleanly on supports_voice_profiles=False
        with pytest.raises(ConfigurationError, match="does not support saving voice profiles"):
            PodcastPipeline(prov_1).run(
                script,
                PipelineConfig(
                    output_path=tmp_path / "out_sv.wav",
                    save_voices_dir=tmp_path / "voices_out",
                    no_cache=True,
                ),
            )

    # Run 3 against a DIFFERENT base_url busts cache via cache_fingerprint()
    with _mock_openai_tts_server() as (base_url_2, reqs_2):
        res_3 = PodcastPipeline(OpenAICompatTTSProvider(base_url=base_url_2, api_key="k2")).run(
            script,
            PipelineConfig(output_path=tmp_path / "out3.wav", cache_dir=cache_dir),
        )
        assert res_3.cache_hits == 0
        assert res_3.cache_misses == 4
        assert len(reqs_2) == 4


def test_cli_openai_generate_validate_voices_and_voice_create_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()

    # 1. `podgen voices` & `podgen voices --json` expose commercial/license metadata
    res_voices_txt = runner.invoke(cli, ["voices"])
    assert res_voices_txt.exit_code == 0, res_voices_txt.output
    assert "openai" in res_voices_txt.output
    assert "commercial-safe" in res_voices_txt.output
    assert "CC-BY-NC-4.0" in res_voices_txt.output

    res_voices_json = runner.invoke(cli, ["voices", "--json"])
    assert res_voices_json.exit_code == 0, res_voices_json.output
    payload = json.loads(res_voices_json.output)
    assert payload["providers"]["openai"] is True
    assert payload["providers"]["openai_compat"] is True
    assert payload["provider_capabilities"]["openai"]["commercial_safe"] is True
    assert payload["provider_capabilities"]["openai"]["license_spdx"] == "MIT"
    assert payload["provider_capabilities"]["openai"]["supports_voice_profiles"] is False
    assert payload["provider_capabilities"]["omnivoice"]["commercial_safe"] is False
    assert payload["provider_capabilities"]["omnivoice"]["license_spdx"] == "CC-BY-NC-4.0"

    # 2. `podgen voice-create --provider openai` gated with clear ConfigurationError
    res_vc = runner.invoke(
        cli,
        ["voice-create", "--provider", "openai", "--preset", "alloy", "-o", str(tmp_path / "a.pt")],
    )
    assert res_vc.exit_code == 1
    assert "does not support creating saved voice profiles" in res_vc.output

    # 3. `podgen validate --provider openai` validates OpenAI presets & free-form instruct
    script = tmp_path / "openai_ep.txt"
    script.write_text(
        "Alex: Hello from the OpenAI compatible CLI validation test.\n"
        "Ben: Second speaker with a free-form instruction.\n",
        encoding="utf-8",
    )
    res_val_ok = runner.invoke(
        cli,
        [
            "validate",
            str(script),
            "--provider",
            "openai",
            "--voice",
            "Alex=voice:nova",
            "--voice",
            "Ben=design:Speak warmly like a podcast host",
        ],
    )
    assert res_val_ok.exit_code == 0, res_val_ok.output

    res_val_bad_preset = runner.invoke(
        cli,
        [
            "validate",
            str(script),
            "--provider",
            "openai",
            "--voice",
            "Alex=host_male",
        ],
    )
    assert res_val_bad_preset.exit_code == 1
    assert "Unknown voice preset" in res_val_bad_preset.output

    # 4. `podgen generate --provider openai` works end-to-end against local mock server
    with _mock_openai_tts_server() as (base_url, reqs):
        monkeypatch.setenv("PODGEN_OPENAI_BASE_URL", base_url)
        monkeypatch.setenv("PODGEN_OPENAI_API_KEY", "sk-cli-test")
        out_wav = tmp_path / "cli_openai.wav"
        res_gen = runner.invoke(
            cli,
            [
                "generate",
                str(script),
                "--provider",
                "openai",
                "--voice",
                "Alex=voice:shimmer",
                "--voice",
                "Ben=coral",
                "--no-cache",
                "-o",
                str(out_wav),
            ],
        )
        assert res_gen.exit_code == 0, res_gen.output
        assert out_wav.is_file()
        assert len(reqs) == 2
        assert reqs[0]["body"]["voice"] == "shimmer"
        assert reqs[1]["body"]["voice"] == "coral"
        assert reqs[0]["body"]["model"] == "gpt-4o-mini-tts"


def test_openai_select_auto_voice_and_slice_partial_cache_invariance(tmp_path: Path) -> None:
    # 1. Direct select_auto_voice unit checks
    assert [
        OpenAICompatTTSProvider.select_auto_voice(i).voice_id
        for i in range(len(OPENAI_AUTO_VOICES) + 1)
    ] == [*OPENAI_AUTO_VOICES, OPENAI_AUTO_VOICES[0]]
    p_echo = OpenAICompatTTSProvider.select_auto_voice(1, "en", denoise=False)
    assert p_echo == VoiceProfile(mode="voice", voice_id="echo", denoise=False)

    for bad_idx in (-1, True, False):
        with pytest.raises(VoiceValidationError):
            OpenAICompatTTSProvider.select_auto_voice(bad_idx)  # type: ignore[arg-type]

    # 2. Pipeline invariance across Ben-only slice, subsequent full render, partial cache hit, and explicit Ben=auto
    script = tmp_path / "two_speakers.txt"
    script.write_text(
        "Alex: Turn one opening remarks from Alex.\n"
        "Ben: Turn two response from Ben.\n"
        "Alex: Turn three follow up from Alex.\n"
        "Ben: Turn four closing thoughts from Ben.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".podgen_cache"

    with _mock_openai_tts_server() as (base_url, reqs):
        # (a) Fresh Ben-only slice (--turns 2) MUST assign Ben "echo" (index 1), NOT "alloy".
        plan_slice = PodcastPipeline().plan(
            script,
            PipelineConfig(provider="openai", cache_dir=cache_dir, turns_slice="2"),
        )
        assert [s.speaker for s in plan_slice.speakers] == ["Ben"]
        assert plan_slice.speakers[0].voice_id == "echo"

        res_slice = PodcastPipeline(OpenAICompatTTSProvider(base_url=base_url, api_key="k")).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "ben_slice.wav",
                cache_dir=cache_dir,
                turns_slice="2",
            ),
        )
        assert res_slice.cache_hits == 0
        assert res_slice.cache_misses == 1
        assert len(reqs) == 1
        assert reqs[0]["body"]["voice"] == "echo"
        assert "Turn two" in reqs[0]["body"]["input"]

        # (b) Subsequent full render MUST hit Ben's cached Turn 2 ("echo") and synthesize
        # Alex with "alloy" (Turns 1 & 3) and Ben Turn 4 with "echo".
        reqs.clear()
        res_full = PodcastPipeline(OpenAICompatTTSProvider(base_url=base_url, api_key="k")).run(
            script,
            PipelineConfig(output_path=tmp_path / "full.wav", cache_dir=cache_dir),
        )
        assert res_full.cache_hits == 1
        assert res_full.cache_misses == 3
        assert [(r["body"]["voice"], r["body"]["input"]) for r in reqs] == [
            ("alloy", "Turn one opening remarks from Alex."),
            ("alloy", "Turn three follow up from Alex."),
            ("echo", "Turn four closing thoughts from Ben."),
        ]

        # (c) Partial cache hit: Alex Turns 1 & 3 + Ben Turn 2 hit cache, Ben Turn 4 edited -> still "echo"!
        script.write_text(
            "Alex: Turn one opening remarks from Alex.\n"
            "Ben: Turn two response from Ben.\n"
            "Alex: Turn three follow up from Alex.\n"
            "Ben: Turn four revised closing thoughts from Ben.\n",
            encoding="utf-8",
        )
        reqs.clear()
        res_partial = PodcastPipeline(OpenAICompatTTSProvider(base_url=base_url, api_key="k")).run(
            script,
            PipelineConfig(output_path=tmp_path / "partial.wav", cache_dir=cache_dir),
        )
        assert res_partial.cache_hits == 3
        assert res_partial.cache_misses == 1
        assert len(reqs) == 1
        assert reqs[0]["body"]["voice"] == "echo"
        assert "revised" in reqs[0]["body"]["input"]

        # (d) Explicit Ben=auto in a fresh Ben-only slice ALSO preserves full-script index ("echo").
        reqs.clear()
        res_explicit_auto = PodcastPipeline(
            OpenAICompatTTSProvider(base_url=base_url, api_key="k")
        ).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "ben_explicit_auto.wav",
                no_cache=True,
                turns_slice="2",
                voices={"Ben": VoiceProfile(mode="auto")},
            ),
        )
        assert res_explicit_auto.cache_misses == 1
        assert len(reqs) == 1
        assert reqs[0]["body"]["voice"] == "echo"
