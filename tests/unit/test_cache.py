"""Unit tests for two-level atomic PodgenCache (.podgen_cache/turns + prompts)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from podgen.audio.buffer import AudioBuffer
from podgen.cache import (
    CACHE_SCHEMA_VERSION,
    PodgenCache,
    compute_prompt_key,
    compute_turn_key,
    sha256_file_bytes,
)
from podgen.exceptions import CacheError
from podgen.models import VoiceHandle, VoiceProfile
from podgen.tts.fake import FakeTTSProvider


def test_cache_directories_created_lazily_and_atomic_writes_clean(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    cache = PodgenCache(cache_dir)
    assert not cache_dir.exists()

    samples = (0.1 * np.sin(2.0 * np.pi * 220.0 * np.arange(2400) / 24000.0)).astype(np.float32)
    buf = AudioBuffer(samples=samples, sample_rate=24000)
    turn_key = "abc123"
    wav_path = cache.save_turn(turn_key, buf, metadata={"speaker": "Alex"})

    assert cache.turns_dir.is_dir()
    assert wav_path.is_file()
    assert (cache.turns_dir / f"{turn_key}.json").is_file()
    assert not list(cache.turns_dir.glob(".tmp_*"))

    loaded = cache.get_turn(turn_key)
    assert loaded is not None
    assert loaded.sample_rate == 24000
    assert loaded.num_channels == 1
    assert np.allclose(loaded.samples, buf.samples, atol=1e-6)


def test_sha256_file_bytes_chunked_and_missing_error(tmp_path: Path) -> None:
    big_file = tmp_path / "big.bin"
    payload = b"PodGen-Chunk-Test-" * 10000  # > 170 KiB (multi-chunk)
    big_file.write_bytes(payload)

    assert sha256_file_bytes(big_file) == hashlib.sha256(payload).hexdigest()

    with pytest.raises(CacheError, match="Failed to read file"):
        sha256_file_bytes(tmp_path / "missing.bin")


def test_prompt_and_turn_key_determinism_and_denoise_isolation(tmp_path: Path) -> None:
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), np.full(2400, 0.1, dtype=np.float32), 24000)

    prof_pt = tmp_path / "voice.pt"
    prof_pt.write_text('{"podgen_fake_voice_profile": 1}', encoding="utf-8")

    assert (
        compute_prompt_key(
            provider_name="omnivoice",
            model_id="k2-fsa/OmniVoice",
            mode="design",
            lock_voice=False,
        )
        == "unlocked"
    )
    assert (
        compute_prompt_key(
            provider_name="omnivoice",
            model_id="k2-fsa/OmniVoice",
            mode="auto",
            lock_voice=False,
        )
        == "unlocked"
    )

    # Clone key sensitive to ref_audio bytes & asr_model only when ref_text is empty
    clone_k1 = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="clone",
        ref_audio=ref_wav,
        ref_text=None,
        asr_model_id="asr-a",
    )
    clone_k2 = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="clone",
        ref_audio=ref_wav,
        ref_text=None,
        asr_model_id="asr-b",
    )
    assert clone_k1 != clone_k2

    clone_txt_a = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="clone",
        ref_audio=ref_wav,
        ref_text="Hello world",
        asr_model_id="asr-a",
    )
    clone_txt_b = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="clone",
        ref_audio=ref_wav,
        ref_text="Hello world",
        asr_model_id="asr-b",
    )
    assert clone_txt_a == clone_txt_b

    sf.write(str(ref_wav), np.full(2400, 0.2, dtype=np.float32), 24000)
    clone_modified = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="clone",
        ref_audio=ref_wav,
        ref_text="Hello world",
        asr_model_id="asr-a",
    )
    assert clone_modified != clone_txt_a

    # Profile key sensitive to profile_path bytes
    prof_k1 = compute_prompt_key(
        provider_name="fake",
        model_id="m",
        mode="profile",
        profile_path=prof_pt,
    )
    prof_pt.write_text('{"podgen_fake_voice_profile": 1, "x": 2}', encoding="utf-8")
    prof_k2 = compute_prompt_key(
        provider_name="fake",
        model_id="m",
        mode="profile",
        profile_path=prof_pt,
    )
    assert prof_k1 != prof_k2

    # Denoise affects turn_key ONLY, NOT prompt_key
    p_key = compute_prompt_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        mode="design",
        lock_voice=True,
        canonical_instruct="male, middle-aged, low pitch",
        anchor_text="Welcome back everyone to the show today.",
        anchor_language="en",
        anchor_seed=123,
    )
    t_denoise_true = compute_turn_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        prompt_key=p_key,
        turn_text="Hello there.",
        effective_instruct="male, middle-aged, low pitch",
        effective_language="en",
        effective_speed=1.0,
        turn_seed=456,
        denoise=True,
    )
    t_denoise_false = compute_turn_key(
        provider_name="omnivoice",
        model_id="k2-fsa/OmniVoice",
        prompt_key=p_key,
        turn_text="Hello there.",
        effective_instruct="male, middle-aged, low pitch",
        effective_language="en",
        effective_speed=1.0,
        turn_seed=456,
        denoise=False,
    )
    assert t_denoise_true != t_denoise_false


def test_prompt_save_and_corrupt_entry_recovery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    provider = FakeTTSProvider()
    profile = VoiceProfile(mode="design", preset="host_male")
    handle = provider.prepare_voice("Alex", profile, anchor_text="Hello everyone on this podcast.")

    p_key = "prompt_001"
    pt_path = cache.save_prompt(p_key, handle, provider)
    assert pt_path.is_file()
    assert cache.get_prompt_path(p_key) == pt_path
    assert not list(cache.prompts_dir.glob(".tmp_*"))

    # Corrupt fake .pt JSON
    pt_path.write_text("{corrupt json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="podgen.cache"):
        assert cache.get_prompt_path(p_key) is None
    assert "Corrupt cache entry prompt_001; regenerating" in caplog.text
    assert not pt_path.exists()
    assert not (cache.prompts_dir / f"{p_key}.json").exists()

    # Empty .pt recovery
    pt_path = cache.save_prompt(p_key, handle, provider)
    pt_path.write_bytes(b"")
    assert cache.get_prompt_path(p_key) is None
    assert not pt_path.exists()

    # Wrong schema_version in prompt .json
    pt_path = cache.save_prompt(p_key, handle, provider)
    meta_path = cache.prompts_dir / f"{p_key}.json"
    meta_path.write_text(json.dumps({"schema_version": 999, "provider": "fake"}), encoding="utf-8")
    assert cache.get_prompt_path(p_key) is None
    assert not pt_path.exists()
    assert not meta_path.exists()

    # Corrupt turn .wav and .json recovery
    buf = AudioBuffer(samples=np.full((1200, 1), 0.1, dtype=np.float32), sample_rate=24000)
    t_key = "turn_001"
    wav_path = cache.save_turn(t_key, buf)
    wav_path.write_bytes(b"not-a-wav-file")
    assert cache.get_turn(t_key) is None
    assert not wav_path.exists()
    assert not (cache.turns_dir / f"{t_key}.json").exists()

    # Zero-frame WAV recovery
    wav_path = cache.save_turn(t_key, buf)
    sf.write(str(wav_path), np.zeros((0, 1), dtype=np.float32), 24000)
    assert cache.get_turn(t_key) is None
    assert not wav_path.exists()

    # Wrong schema_version in turn metadata
    wav_path = cache.save_turn(t_key, buf)
    t_meta = cache.turns_dir / f"{t_key}.json"
    t_meta.write_text(json.dumps({"schema_version": CACHE_SCHEMA_VERSION + 1}), encoding="utf-8")
    assert cache.get_turn(t_key) is None
    assert not wav_path.exists()
    assert not t_meta.exists()

    # Unlocked prompt cannot be cached
    unlocked = VoiceHandle(
        speaker="Alex",
        provider_name="fake",
        prompt_key="unlocked",
        mode="design",
        payload=None,
    )
    with pytest.raises(CacheError):
        cache.save_prompt("unlocked", unlocked, provider)


def test_get_prompt_path_allows_non_fake_json_prompt_and_rejects_fake_cross_load(
    tmp_path: Path,
) -> None:
    import json as _json

    class _JsonOmniDouble:
        name = "omnivoice"

        def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
            _ = handle
            path.write_text(_json.dumps({"fake_omnivoice_prompt": "alex"}), encoding="utf-8")

    cache = PodgenCache(tmp_path / ".podgen_cache")
    handle = VoiceHandle(
        speaker="Alex",
        provider_name="omnivoice",
        prompt_key="omni_json",
        mode="design",
        payload={"tag": "alex"},
    )
    pt_path = cache.save_prompt("omni_json", handle, _JsonOmniDouble())  # type: ignore[arg-type]
    assert cache.get_prompt_path("omni_json") == pt_path

    # Cross-loaded fake profile JSON under non-fake provider must still be rejected
    pt_path.write_text(_json.dumps({"podgen_fake_voice_profile": 1}), encoding="utf-8")
    assert cache.get_prompt_path("omni_json") is None
    assert not pt_path.exists()

    # Corrupt JSON under non-fake provider must be purged cleanly
    pt_path = cache.save_prompt("omni_json", handle, _JsonOmniDouble())  # type: ignore[arg-type]
    pt_path.write_text("{broken json", encoding="utf-8")
    assert cache.get_prompt_path("omni_json") is None
    assert not pt_path.exists()


def test_get_turn_corrupt_wav_recovery_without_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _name: None)

    cache = PodgenCache(tmp_path / ".podgen_cache")
    buf = AudioBuffer(samples=np.full((1200, 1), 0.1, dtype=np.float32), sample_rate=24000)

    for t_key, corrupt_bytes in (
        ("corrupt_bytes_no_ffmpeg", b"not-a-wav-file"),
        ("empty_wav_no_ffmpeg", b""),
    ):
        wav_path = cache.save_turn(t_key, buf)
        meta_path = cache.turns_dir / f"{t_key}.json"
        wav_path.write_bytes(corrupt_bytes)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="podgen.cache"):
            assert cache.get_turn(t_key) is None
        assert f"Corrupt cache entry {t_key}; regenerating" in caplog.text
        assert not wav_path.exists()
        assert not meta_path.exists()


def test_cache_stats_and_selective_clear(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")

    # Non-existent cache dir reports zeros cleanly without creating directories.
    empty_stats = cache.stats()
    assert empty_stats.turn_entries == 0
    assert empty_stats.prompt_entries == 0
    assert empty_stats.total_bytes == 0
    assert not cache.cache_dir.exists()
    assert cache.clear() == 0

    buf = AudioBuffer(samples=np.full((1200, 1), 0.1, dtype=np.float32), sample_rate=24000)
    cache.save_turn("turn_a", buf)
    cache.save_turn("turn_b", buf)

    provider = FakeTTSProvider()
    handle = provider.prepare_voice("Alex", VoiceProfile(mode="design", preset="host_male"))
    cache.save_prompt("prompt_a", handle, provider)

    # Temp files are ignored by stats().
    (cache.turns_dir / ".tmp_ignored.wav").write_bytes(b"temp")

    st = cache.stats()
    assert st.turn_entries == 2
    assert st.prompt_entries == 1
    assert st.total_bytes > 0

    # Clear turns only -> prompts remain intact.
    removed_turns = cache.clear(turns=True, prompts=False)
    assert removed_turns >= 4  # 2 wav + 2 json (+ temp)
    st_after_turns = cache.stats()
    assert st_after_turns.turn_entries == 0
    assert st_after_turns.prompt_entries == 1
    assert cache.get_prompt_path("prompt_a") is not None

    # Clear prompts only -> cache is empty.
    removed_prompts = cache.clear(turns=False, prompts=True)
    assert removed_prompts == 2  # 1 pt + 1 json
    st_final = cache.stats()
    assert st_final.turn_entries == 0
    assert st_final.prompt_entries == 0
    assert st_final.total_bytes == 0
