"""Zero-weight DI contract tests for OmniVoiceProvider and all 9 upstream bug mitigations."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from podgen.audio.buffer import AudioBuffer
from podgen.exceptions import (
    ConfigurationError,
    MissingDependencyError,
    TTSSynthesisError,
    VoiceValidationError,
)
from podgen.models import SynthesisRequest, VoiceProfile
from podgen.tts.omnivoice import (
    TRAILING_SILENCE_SAMPLES,
    OmniVoiceModelProtocol,
    OmniVoiceProvider,
    resolve_device_and_dtype,
)


class _DummyPrompt:
    def __init__(self, tag: str = "prompt") -> None:
        self.tag = tag
        self.saved_paths: list[str] = []

    def save(self, path: str) -> None:
        Path(path).write_bytes(b"OMNIVOICE_PROMPT_BIN:" + self.tag.encode("utf-8"))
        self.saved_paths.append(path)


class _MockOmniVoiceModel:
    def __init__(
        self,
        *,
        sampling_rate: int = 24000,
        device: str = "cpu",
        duration_s: float = 2.0,
        fail_first_oom: bool = False,
        fail_always_oom: bool = False,
    ) -> None:
        self.sampling_rate = sampling_rate
        self.device = device
        self.duration_s = duration_s
        self.fail_first_oom = fail_first_oom
        self.fail_always_oom = fail_always_oom
        self.generate_calls: list[dict[str, Any]] = []
        self.clone_prompt_calls: list[dict[str, Any]] = []
        self._oom_raised = False

    def generate(self, text: str | list[str], **kwargs: Any) -> list[NDArray[np.float32]]:
        self.generate_calls.append({"text": text, **kwargs})
        if self.fail_always_oom or (self.fail_first_oom and not self._oom_raised):
            self._oom_raised = True
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        n = max(1, round(self.duration_s * self.sampling_rate))
        t = np.arange(n, dtype=np.float64) / float(self.sampling_rate)
        wav = (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        return [wav]

    def create_voice_clone_prompt(
        self,
        ref_audio: str | tuple[NDArray[np.float32], int],
        ref_text: str | None = None,
        preprocess_prompt: bool = True,
    ) -> Any:
        self.clone_prompt_calls.append(
            {
                "ref_audio": ref_audio,
                "ref_text": ref_text,
                "preprocess_prompt": preprocess_prompt,
            }
        )
        return _DummyPrompt(tag=ref_text or "clone")

    def supported_language_ids(self) -> set[str]:
        return {"en", "zh"}

    def supported_language_names(self) -> set[str]:
        return {"English", "Chinese"}


def test_mock_model_satisfies_protocol() -> None:
    model = _MockOmniVoiceModel()
    assert isinstance(model, OmniVoiceModelProtocol)

    bool_sr_model = _MockOmniVoiceModel()
    bool_sr_model.sampling_rate = True  # type: ignore[assignment]
    assert OmniVoiceProvider(model=bool_sr_model).sample_rate == 24000


def test_is_available_uses_find_spec_without_importing_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_find_spec(name: str) -> object | None:
        calls.append(name)
        return object() if name in {"omnivoice", "torch"} else None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    assert OmniVoiceProvider.is_available() is True
    assert calls == ["omnivoice", "torch"]

    def missing_omnivoice(name: str) -> object | None:
        return None if name == "omnivoice" else object()

    monkeypatch.setattr(importlib.util, "find_spec", missing_omnivoice)
    assert OmniVoiceProvider.is_available() is False


def test_preload_closed_vocab_validation_rejects_before_model_loader() -> None:
    loader_called = False

    def fail_if_loaded(**_: Any) -> OmniVoiceModelProtocol:
        nonlocal loader_called
        loader_called = True
        return _MockOmniVoiceModel()

    provider = OmniVoiceProvider(model_loader=fail_if_loaded)
    bad_profile = VoiceProfile(mode="design", instruct="male, warm, calm")
    with pytest.raises(VoiceValidationError):
        provider.prepare_voice("Alex", bad_profile, anchor_text="Hello there everyone today.")
    assert loader_called is False


def test_resolve_device_and_dtype_issue_172(caplog: pytest.LogCaptureFixture) -> None:
    class _FakeTorch:
        def __init__(self, *, cuda: bool = False, xpu: bool = False, mps: bool = False) -> None:
            self.cuda = types.SimpleNamespace(is_available=lambda: cuda)
            self.xpu = types.SimpleNamespace(is_available=lambda: xpu)
            self.backends = types.SimpleNamespace(
                mps=types.SimpleNamespace(is_available=lambda: mps)
            )

    assert resolve_device_and_dtype("auto", "auto", torch_module=_FakeTorch(cuda=True)) == (
        "cuda",
        "float16",
    )
    assert resolve_device_and_dtype("auto", "auto", torch_module=_FakeTorch(xpu=True)) == (
        "xpu",
        "float16",
    )
    assert resolve_device_and_dtype("auto", "auto", torch_module=_FakeTorch(mps=True)) == (
        "mps",
        "float32",
    )
    assert resolve_device_and_dtype("auto", "auto", torch_module=_FakeTorch()) == (
        "cpu",
        "float32",
    )

    with pytest.raises(ConfigurationError, match="CPU"):
        resolve_device_and_dtype("cpu", "float16", torch_module=_FakeTorch())

    with caplog.at_level(logging.WARNING):
        dev, dt = resolve_device_and_dtype("mps", "float16", torch_module=_FakeTorch(mps=True))
    assert (dev, dt) == ("mps", "float16")
    assert "#172" in caplog.text


def test_import_torch_sets_expandable_segments_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    fake_torch = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    from podgen.tts.omnivoice import _import_torch

    loaded = _import_torch()
    assert loaded is fake_torch
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"


def test_anchor_and_clone_inference_mode_282_and_trailing_pad_256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inference_entries = 0
    empty_cache_calls = 0

    @contextlib.contextmanager
    def fake_inference_mode() -> Any:
        nonlocal inference_entries
        inference_entries += 1
        yield

    def fake_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = fake_inference_mode  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _: None  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=fake_empty_cache,
        manual_seed_all=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    model = _MockOmniVoiceModel(device="cuda:0", duration_s=2.0)
    provider = OmniVoiceProvider(model=model)
    profile = VoiceProfile(mode="design", preset="host_male")

    handle = provider.prepare_voice(
        "Alex",
        profile,
        anchor_text="Welcome back everyone to another episode on audio engineering today.",
        anchor_language="en",
        anchor_seed=123,
    )

    assert handle.anchor_audio is not None
    assert isinstance(handle.anchor_audio, AudioBuffer)
    assert len(model.clone_prompt_calls) == 1
    assert inference_entries >= 1
    assert empty_cache_calls >= 1

    ref_tuple = model.clone_prompt_calls[0]["ref_audio"]
    padded_arr, sr = ref_tuple
    assert sr == 24000
    assert padded_arr.ndim == 1
    assert np.all(padded_arr[-TRAILING_SILENCE_SAMPLES:] == 0.0)


def test_clone_mode_decodes_stereo_mp3_or_wav_and_enforces_duration_guards(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _MockOmniVoiceModel()
    provider = OmniVoiceProvider(model=model)

    # Stereo 44.1 kHz 3.0s WAV -> converted to 24 kHz mono + 4800 zero pad (#278, #256)
    stereo_path = tmp_path / "stereo_ref.wav"
    sr_in = 44100
    t = np.arange(sr_in * 3, dtype=np.float64) / sr_in
    mono = (0.2 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
    sf.write(str(stereo_path), np.tile(mono[:, None], (1, 2)), sr_in)

    handle = provider.prepare_voice(
        "Ben",
        VoiceProfile(mode="clone", ref_audio=stereo_path, ref_text="Hello world"),
    )
    assert handle.mode == "clone"
    padded, out_sr = model.clone_prompt_calls[-1]["ref_audio"]
    assert out_sr == 24000
    assert len(padded) == 3 * 24000 + TRAILING_SILENCE_SAMPLES

    # Silent ref_audio rejected
    silent_path = tmp_path / "silent.wav"
    sf.write(str(silent_path), np.zeros(24000, dtype=np.float32), 24000)
    with pytest.raises(VoiceValidationError, match="silent"):
        provider.prepare_voice("Ben", VoiceProfile(mode="clone", ref_audio=silent_path))

    # >20s warns
    long_22 = tmp_path / "long22.wav"
    sf.write(str(long_22), np.full(24000 * 22, 0.1, dtype=np.float32), 24000)
    with caplog.at_level(logging.WARNING):
        provider.prepare_voice("Ben", VoiceProfile(mode="clone", ref_audio=long_22))
    assert ">20s" in caplog.text

    # >30s with ref_text fails fast
    long_32 = tmp_path / "long32.wav"
    sf.write(str(long_32), np.full(24000 * 32, 0.1, dtype=np.float32), 24000)
    with pytest.raises(VoiceValidationError, match=r"30\.0s"):
        provider.prepare_voice(
            "Ben",
            VoiceProfile(mode="clone", ref_audio=long_32, ref_text="Too long"),
        )


def test_synthesize_mitigations_chunking_oom_286_310_drone_and_lang_adapt(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    empty_cache_calls = 0

    def fake_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda _: None  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=fake_empty_cache,
        manual_seed_all=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 1. OOM recovery retries once with smaller chunks (outside except)
    oom_model = _MockOmniVoiceModel(device="cuda", fail_first_oom=True, duration_s=0.5)
    provider = OmniVoiceProvider(model=oom_model)
    long_text = " ".join(f"token{i}" for i in range(45))
    req = SynthesisRequest(
        text=long_text,
        speaker="Alex",
        profile=VoiceProfile(mode="design", preset="host_male"),
        language="zh",
        speed=1.25,
        seed=7,
        denoise=False,
        num_step=16,
        guidance_scale=3.0,
    )
    synth = provider.synthesize(req)
    assert synth.sample_rate == 24000
    assert synth.samples.dtype == np.float32
    assert empty_cache_calls >= 1

    # Verify batch=1 string, float speed (#286), pad_duration=0.0, denoise=False, adapted instruct
    last_call = oom_model.generate_calls[-1]
    assert isinstance(last_call["text"], str)
    assert isinstance(last_call["speed"], float) and last_call["speed"] == 1.25
    assert last_call["pad_duration"] == 0.0
    assert last_call["fade_duration"] == 0.015
    assert last_call["denoise"] is False
    assert last_call["num_step"] == 16
    assert last_call["guidance_scale"] == 3.0
    # american accent stripped for zh!
    assert "american accent" not in last_call["instruct"]

    # 2. Persistent OOM raises TTSSynthesisError
    always_oom = _MockOmniVoiceModel(device="cuda", fail_always_oom=True)
    with pytest.raises(TTSSynthesisError, match="OOM retry"):
        OmniVoiceProvider(model=always_oom).synthesize(req)

    # 3. Drone warning & #310 warning when unlocked
    clean_model = _MockOmniVoiceModel()
    p_clean = OmniVoiceProvider(model=clean_model)
    with caplog.at_level(logging.WARNING):
        p_clean.synthesize(
            SynthesisRequest(
                text="[laughter] Short.",
                speaker="Alex",
                profile=VoiceProfile(mode="auto", lock_voice=False),
            )
        )
        p_clean.synthesize(
            SynthesisRequest(
                text="[B EY1 S] guitar solo.",
                speaker="Alex",
                profile=VoiceProfile(mode="auto", lock_voice=False),
            )
        )
    assert "drone" in caplog.text.lower()
    assert "#310" in caplog.text


def test_normalize_text_tn_precheck_runs_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader_called = False

    def fail_loader(**_: Any) -> OmniVoiceModelProtocol:
        nonlocal loader_called
        loader_called = True
        return _MockOmniVoiceModel()

    orig_find_spec = importlib.util.find_spec

    def no_tn_find_spec(name: str, package: str | None = None) -> Any:
        if name == "tn":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", no_tn_find_spec)
    provider = OmniVoiceProvider(model_loader=fail_loader, normalize_text=True)

    req_en = SynthesisRequest(
        text="Episode 42 starts now.",
        speaker="Alex",
        profile=VoiceProfile(mode="auto"),
        language="en",
        normalize_text=True,
    )
    with pytest.raises(MissingDependencyError, match="conda install -c conda-forge pynini"):
        provider.synthesize(req_en)
    assert loader_called is False

    # Non-EN/ZH language (e.g. "es") does not require tn — even with lazy model_loader!
    lazy_loaded = False

    def ok_loader(**_: Any) -> OmniVoiceModelProtocol:
        nonlocal lazy_loaded
        lazy_loaded = True
        return _MockOmniVoiceModel()

    ok_provider = OmniVoiceProvider(model_loader=ok_loader, normalize_text=True)
    res = ok_provider.synthesize(
        SynthesisRequest(
            text="Hola amigos.",
            speaker="Alex",
            profile=VoiceProfile(mode="auto"),
            language="es",
            normalize_text=True,
        )
    )
    assert lazy_loaded is True
    assert res.samples.size > 0


def test_fake_pt_magic_byte_sniffing_rejects_before_prompt_loader(tmp_path: Path) -> None:
    fake_pt = tmp_path / "alex.pt"
    fake_pt.write_text(
        json.dumps({"podgen_fake_voice_profile": 1, "f0_hz": 140.0, "fingerprint": "abc"}),
        encoding="utf-8",
    )
    prompt_loader_called = False

    def fake_prompt_loader(_: Path) -> Any:
        nonlocal prompt_loader_called
        prompt_loader_called = True
        return _DummyPrompt()

    provider = OmniVoiceProvider(
        model=_MockOmniVoiceModel(),
        prompt_loader=fake_prompt_loader,
    )
    with pytest.raises(VoiceValidationError, match="FakeTTSProvider"):
        provider.prepare_voice("Alex", VoiceProfile(mode="profile", profile_path=fake_pt))
    assert prompt_loader_called is False


def test_cached_prompt_and_cached_anchor_and_save_and_close(tmp_path: Path) -> None:
    model = _MockOmniVoiceModel()
    loaded_paths: list[Path] = []

    def prompt_loader(p: Path) -> Any:
        loaded_paths.append(p)
        return _DummyPrompt(tag="loaded")

    provider = OmniVoiceProvider(model=model, prompt_loader=prompt_loader)

    # Save and reload binary prompt
    handle = provider.prepare_voice(
        "Alex",
        VoiceProfile(mode="design", preset="host_male"),
        anchor_text="Welcome everyone to our podcast episode on reliable audio pipelines.",
    )
    saved_pt = tmp_path / "sub" / "alex.pt"
    provider.save_voice_handle(handle, saved_pt)
    assert saved_pt.is_file()

    reloaded = provider.prepare_voice(
        "Alex",
        VoiceProfile(mode="design", preset="host_male"),
        cached_prompt_path=saved_pt,
    )
    assert loaded_paths == [saved_pt]
    assert reloaded.payload.tag == "loaded"

    # cached_anchor_audio skips generate() and calls create_voice_clone_prompt()
    gen_before = len(model.generate_calls)
    clone_before = len(model.clone_prompt_calls)
    anchor_wav = (0.1 * np.sin(2.0 * np.pi * 150.0 * np.arange(48000) / 24000.0)).astype(np.float32)
    recovered = provider.prepare_voice(
        "Alex",
        VoiceProfile(mode="design", preset="host_male"),
        anchor_text="Cached anchor text",
        cached_anchor_audio=(anchor_wav, 24000),
    )
    assert len(model.generate_calls) == gen_before
    assert len(model.clone_prompt_calls) == clone_before + 1
    assert recovered.anchor_audio is not None

    # Anchor <1.5s rejected
    short_provider = OmniVoiceProvider(model=_MockOmniVoiceModel(duration_s=0.5))
    with pytest.raises(TTSSynthesisError, match="too short"):
        short_provider.prepare_voice(
            "Alex",
            VoiceProfile(mode="auto"),
            anchor_text="Short audio response.",
        )

    assert len(provider.list_presets()) == 17
    provider.close()
    assert provider._model is None


def test_init_rejects_cpu_float16_preload_without_torch_or_loader(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    loader_called = False
    is_avail_called = False
    import_torch_called = False

    def fail_loader(**_: Any) -> OmniVoiceModelProtocol:
        nonlocal loader_called
        loader_called = True
        return _MockOmniVoiceModel()

    def fail_is_available(cls: type[OmniVoiceProvider]) -> bool:
        nonlocal is_avail_called
        is_avail_called = True
        return False

    def fail_import_torch() -> Any:
        nonlocal import_torch_called
        import_torch_called = True
        raise AssertionError("_import_torch should not be called when device != 'auto'")

    monkeypatch.setattr(OmniVoiceProvider, "is_available", classmethod(fail_is_available))
    monkeypatch.setattr("podgen.tts.omnivoice._import_torch", fail_import_torch)

    for dev, dt in (("cpu", "float16"), (" CPU ", " FLOAT16 ")):
        with pytest.raises(ConfigurationError, match="CPU"):
            OmniVoiceProvider(device=dev, dtype=dt, model_loader=fail_loader)

    assert loader_called is False
    assert is_avail_called is False
    assert import_torch_called is False

    # Valid explicit device/dtype combinations also avoid importing torch in __init__
    cpu_ok = OmniVoiceProvider(device="cpu", dtype="float32", model_loader=fail_loader)
    assert cpu_ok._device == "cpu"
    assert import_torch_called is False

    with caplog.at_level(logging.WARNING):
        mps_warn = OmniVoiceProvider(device="mps", dtype="float16", model_loader=fail_loader)
    assert mps_warn._device == "mps"
    assert "#172" in caplog.text
    assert import_torch_called is False
