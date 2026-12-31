"""Unit tests for two-level atomic PodgenCache (.podgen_cache/turns + prompts)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from podgen.audio.buffer import AudioBuffer
from podgen.cache import (
    CACHE_SCHEMA_VERSION,
    CachePruneResult,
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


# ---------------------------------------------------------------------------
# Pruning (PodgenCache.prune) and touch-on-hit
# ---------------------------------------------------------------------------

NOW = 1_800_000_000.0
DAY = 86400.0


def _set_mtime(path: Path, mtime: float) -> None:
    os.utime(path, (mtime, mtime))


def _seed_turn(
    cache: PodgenCache, key: str, *, age_days: float, wav_size: int = 100, json_size: int = 10
) -> tuple[Path, Path]:
    """Create a turn pair of exactly wav_size + json_size bytes, last used age_days ago."""
    cache.turns_dir.mkdir(parents=True, exist_ok=True)
    wav, meta = cache.turn_paths(key)
    wav.write_bytes(b"w" * wav_size)
    meta.write_bytes(b"j" * json_size)
    for path in (wav, meta):
        _set_mtime(path, NOW - age_days * DAY)
    return wav, meta


def _seed_prompt(
    cache: PodgenCache,
    key: str,
    *,
    age_days: float,
    ext: str = ".pt",
    data_size: int = 200,
    meta_size: int = 20,
) -> tuple[Path, Path]:
    cache.prompts_dir.mkdir(parents=True, exist_ok=True)
    data, meta = cache.prompt_paths(key, ext=ext)
    data.write_bytes(b"p" * data_size)
    meta.write_bytes(b"m" * meta_size)
    for path in (data, meta):
        _set_mtime(path, NOW - age_days * DAY)
    return data, meta


def _assert_matches_stats(cache: PodgenCache, result: CachePruneResult) -> None:
    st = cache.stats()
    assert result.remaining_turn_entries == st.turn_entries
    assert result.remaining_prompt_entries == st.prompt_entries
    assert result.remaining_bytes == st.total_bytes


def test_prune_age_removes_only_entries_older_than_cutoff(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    old_turn = _seed_turn(cache, "t_old", age_days=10.5)
    new_turn = _seed_turn(cache, "t_new", age_days=9.5)
    old_prompt = _seed_prompt(cache, "p_old", age_days=11)
    new_prompt = _seed_prompt(cache, "p_new", age_days=1)

    result = cache.prune(max_age_days=10, now=NOW)

    assert not any(p.exists() for p in (*old_turn, *old_prompt))
    assert all(p.exists() for p in (*new_turn, *new_prompt))
    assert result == CachePruneResult(
        dry_run=False,
        removed_turn_entries=1,
        removed_prompt_entries=1,
        removed_orphan_files=0,
        removed_tmp_files=0,
        removed_bytes=110 + 220,
        remaining_turn_entries=1,
        remaining_prompt_entries=1,
        remaining_bytes=110 + 220,
    )


def test_prune_age_boundary_is_strictly_older(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    exact = _seed_turn(cache, "t_exact", age_days=10)
    result = cache.prune(max_age_days=10, now=NOW)
    assert result.removed_turn_entries == 0
    assert all(p.exists() for p in exact)


def test_prune_entry_recency_is_newest_mtime_in_pair(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    wav, meta = _seed_turn(cache, "t_mixed", age_days=30)
    _set_mtime(meta, NOW - 1 * DAY)  # sidecar touched recently, wav old
    result = cache.prune(max_age_days=10, now=NOW)
    assert result.removed_turn_entries == 0
    assert wav.exists() and meta.exists()


def test_prune_size_evicts_oldest_first_with_deterministic_tie_and_no_over_evict(
    tmp_path: Path,
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    # Each turn entry is 110 bytes; each prompt entry is 220 bytes.
    t_oldest = _seed_turn(cache, "t_a", age_days=5)
    p_mid = _seed_prompt(cache, "p_b", age_days=4)
    # Same-mtime tie: key order decides (t_c < t_d), so t_c is evicted first.
    t_tie_c = _seed_turn(cache, "t_c", age_days=3)
    t_tie_d = _seed_turn(cache, "t_d", age_days=3)
    t_newest = _seed_turn(cache, "t_e", age_days=1)
    # total = 110*4 + 220 = 660

    # Budget 440: evict t_a (550), p_b (330) -> 330 <= 440 would be reached after t_a+p_b? No:
    # 660 -> 550 (t_a) -> 330 (p_b) which is <= 440, so t_c/t_d must survive.
    result = cache.prune(max_bytes=440, now=NOW)
    assert not any(p.exists() for p in (*t_oldest, *p_mid))
    assert all(p.exists() for p in (*t_tie_c, *t_tie_d, *t_newest))
    assert result.removed_turn_entries == 1
    assert result.removed_prompt_entries == 1
    assert result.removed_bytes == 110 + 220
    assert result.remaining_bytes == 330
    _assert_matches_stats(cache, result)

    # Tie-break: budget 220 needs exactly one more eviction of 110, and t_c (not t_d) goes.
    result2 = cache.prune(max_bytes=220, now=NOW)
    assert not any(p.exists() for p in t_tie_c)
    assert all(p.exists() for p in (*t_tie_d, *t_newest))
    assert result2.removed_turn_entries == 1
    assert result2.remaining_bytes == 220

    # Exactly at budget -> nothing evicted.
    result3 = cache.prune(max_bytes=220, now=NOW)
    assert result3.removed_turn_entries == 0
    assert result3.removed_bytes == 0

    # Budget zero evicts everything.
    result4 = cache.prune(max_bytes=0, now=NOW)
    assert result4.removed_turn_entries == 2
    assert result4.remaining_bytes == 0
    _assert_matches_stats(cache, result4)


def test_prune_combined_age_and_size_budgets(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    ancient = _seed_turn(cache, "t_ancient", age_days=100)
    old = _seed_turn(cache, "t_old", age_days=5)
    mid = _seed_prompt(cache, "p_mid", age_days=3)  # 220
    new = _seed_turn(cache, "t_new", age_days=1)

    # Age removes t_ancient (110). Remaining 110+220+110 = 440 > 350 -> evict t_old (110) -> 330.
    result = cache.prune(max_age_days=30, max_bytes=350, now=NOW)
    assert not any(p.exists() for p in (*ancient, *old))
    assert all(p.exists() for p in (*mid, *new))
    assert result.removed_turn_entries == 2
    assert result.removed_prompt_entries == 0
    assert result.removed_bytes == 220
    assert result.remaining_bytes == 330
    _assert_matches_stats(cache, result)


def test_prune_dry_run_matches_real_run_and_deletes_nothing(tmp_path: Path) -> None:
    def build(root: Path) -> PodgenCache:
        c = PodgenCache(root)
        _seed_turn(c, "t_old", age_days=40)
        _seed_turn(c, "t_new", age_days=1)
        _seed_prompt(c, "p_old", age_days=50)
        _seed_prompt(c, "p_new", age_days=2)
        (c.turns_dir / "t_orphan.wav").write_bytes(b"x" * 7)
        (c.prompts_dir / "p_orphan.json").write_bytes(b"x" * 5)
        tmp_file = c.turns_dir / ".tmp_stale_t.wav"
        tmp_file.write_bytes(b"x" * 3)
        _set_mtime(tmp_file, NOW - 2 * 3600)
        return c

    dry = build(tmp_path / "dry")
    snapshot = sorted(p.relative_to(dry.cache_dir) for p in dry.cache_dir.rglob("*"))
    mtimes = {p: p.stat().st_mtime for p in dry.cache_dir.rglob("*") if p.is_file()}
    dry_result = dry.prune(max_age_days=30, max_bytes=250, dry_run=True, now=NOW)
    assert sorted(p.relative_to(dry.cache_dir) for p in dry.cache_dir.rglob("*")) == snapshot
    assert mtimes == {p: p.stat().st_mtime for p in dry.cache_dir.rglob("*") if p.is_file()}
    assert dry_result.dry_run is True

    real = build(tmp_path / "real")
    real_result = real.prune(max_age_days=30, max_bytes=250, now=NOW)
    assert real_result.dry_run is False
    assert replace(real_result, dry_run=True) == dry_result
    assert dry_result.removed_orphan_files == 2
    assert dry_result.removed_tmp_files == 1
    assert dry_result.removed_turn_entries >= 1
    assert real_result.remaining_bytes < dry.stats().total_bytes
    _assert_matches_stats(real, real_result)


def test_prune_removes_orphans_but_keeps_valid_json_prompt_pair(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    valid_turn = _seed_turn(cache, "t_ok", age_days=1)
    valid_pt = _seed_prompt(cache, "p_pt", age_days=1)
    json_data, json_meta = _seed_prompt(cache, "p_json", age_days=1, ext=".json")
    assert json_meta.name == "p_json.meta.json"

    orphan_wav = cache.turns_dir / "t_lonely.wav"
    orphan_wav.write_bytes(b"a" * 10)
    orphan_turn_meta = cache.turns_dir / "t_meta_only.json"
    orphan_turn_meta.write_bytes(b"b" * 20)
    orphan_prompt = cache.prompts_dir / "p_lonely.pt"
    orphan_prompt.write_bytes(b"c" * 30)
    orphan_prompt_meta = cache.prompts_dir / "p_meta_only.json"
    orphan_prompt_meta.write_bytes(b"d" * 40)
    orphan_prompt_meta2 = cache.prompts_dir / "p_meta2_only.meta.json"
    orphan_prompt_meta2.write_bytes(b"e" * 50)
    stray = cache.turns_dir / "notes.txt"  # not data/sidecar shaped -> untouched
    stray.write_bytes(b"s" * 4)

    # Orphans are removed even though no entry is over any budget.
    result = cache.prune(max_age_days=365, now=NOW)
    assert result.removed_orphan_files == 5
    assert result.removed_bytes == 10 + 20 + 30 + 40 + 50
    assert result.removed_turn_entries == 0
    assert result.removed_prompt_entries == 0
    for gone in (
        orphan_wav,
        orphan_turn_meta,
        orphan_prompt,
        orphan_prompt_meta,
        orphan_prompt_meta2,
    ):
        assert not gone.exists()
    assert all(p.exists() for p in (*valid_turn, *valid_pt, json_data, json_meta, stray))
    assert result.remaining_prompt_entries == 2
    _assert_matches_stats(cache, result)


def test_prune_json_prompt_pair_is_evicted_as_one_entry(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    old = _seed_prompt(cache, "p_json_old", age_days=20, ext=".json")
    keep = _seed_prompt(cache, "p_json_new", age_days=1, ext=".json")
    result = cache.prune(max_age_days=10, now=NOW)
    assert result.removed_prompt_entries == 1
    assert result.removed_orphan_files == 0
    assert not any(p.exists() for p in old)
    assert all(p.exists() for p in keep)
    _assert_matches_stats(cache, result)


def test_prune_stale_tmp_removed_fresh_tmp_kept_and_excluded_from_budget(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    entry = _seed_turn(cache, "t_a", age_days=1)  # 110 bytes
    stale_turn_tmp = cache.turns_dir / ".tmp_1_abc_t.wav"
    stale_turn_tmp.write_bytes(b"x" * 1000)
    stale_prompt_tmp = cache.prompts_dir.joinpath(".tmp_2_def_p.pt")
    cache.prompts_dir.mkdir(parents=True)
    stale_prompt_tmp.write_bytes(b"x" * 500)
    fresh_tmp = cache.turns_dir / ".tmp_3_ghi_t.wav"
    fresh_tmp.write_bytes(b"x" * 9000)
    edge_tmp = cache.turns_dir / ".tmp_4_edge_t.wav"
    edge_tmp.write_bytes(b"x" * 1)
    _set_mtime(stale_turn_tmp, NOW - 3600 - 1)
    _set_mtime(stale_prompt_tmp, NOW - 7200)
    _set_mtime(fresh_tmp, NOW - 3599)
    _set_mtime(edge_tmp, NOW - 3600)  # exactly one hour old is not yet stale

    # Budget fits the entry alone: huge tmp files must not trigger eviction.
    result = cache.prune(max_bytes=110, now=NOW)
    assert result.removed_tmp_files == 2
    assert result.removed_bytes == 1500
    assert result.removed_turn_entries == 0
    assert not stale_turn_tmp.exists() and not stale_prompt_tmp.exists()
    assert fresh_tmp.exists() and edge_tmp.exists()
    assert all(p.exists() for p in entry)
    assert result.remaining_turn_entries == 1  # tmp files never count as entries
    _assert_matches_stats(cache, result)


def test_prune_turns_only_and_prompts_only_scope_budget_to_selected_kind(
    tmp_path: Path,
) -> None:
    def build(root: Path) -> PodgenCache:
        c = PodgenCache(root)
        _seed_turn(c, "t_old", age_days=20)  # 110
        _seed_turn(c, "t_new", age_days=1)  # 110
        _seed_prompt(c, "p_old", age_days=30)  # 220
        _seed_prompt(c, "p_new", age_days=2)  # 220
        (c.prompts_dir / "p_orphan.pt").write_bytes(b"o" * 9)
        (c.turns_dir / "t_orphan.wav").write_bytes(b"o" * 9)
        return c

    # turns-only: budget 110 compares against turn bytes only (220 -> evict t_old).
    # Prompts (440 bytes, with an orphan) are neither counted, evicted nor cleaned.
    cache = build(tmp_path / "a")
    res = cache.prune(max_bytes=110, turns=True, prompts=False, now=NOW)
    assert res.removed_turn_entries == 1
    assert res.removed_prompt_entries == 0
    assert res.removed_orphan_files == 1  # turn orphan only
    assert (cache.prompts_dir / "p_orphan.pt").exists()
    assert not cache.turn_paths("t_old")[0].exists()
    assert cache.turn_paths("t_new")[0].exists()
    assert cache.prompt_paths("p_old")[0].exists() and cache.prompt_paths("p_new")[0].exists()
    assert res.remaining_bytes == 110 + 440 + 9  # whole cache, not just selected kind
    _assert_matches_stats(cache, res)

    # prompts-only: budget 220 compares against prompt bytes only; 330 total turn bytes ignored.
    cache = build(tmp_path / "b")
    res = cache.prune(max_bytes=220, turns=False, prompts=True, now=NOW)
    assert res.removed_prompt_entries == 1
    assert res.removed_turn_entries == 0
    assert res.removed_orphan_files == 1  # prompt orphan only
    assert (cache.turns_dir / "t_orphan.wav").exists()
    assert not cache.prompt_paths("p_old")[0].exists()
    assert cache.prompt_paths("p_new")[0].exists()
    assert cache.turn_paths("t_old")[0].exists() and cache.turn_paths("t_new")[0].exists()
    _assert_matches_stats(cache, res)

    # Age prune honors selection too.
    cache = build(tmp_path / "c")
    res = cache.prune(max_age_days=5, turns=False, prompts=True, now=NOW)
    assert res.removed_prompt_entries == 1 and res.removed_turn_entries == 0
    assert cache.turn_paths("t_old")[0].exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"max_age_days": 0},
        {"max_age_days": -1},
        {"max_age_days": float("nan")},
        {"max_age_days": float("inf")},
        {"max_age_days": True},
        {"max_age_days": "7"},
        {"max_bytes": -1},
        {"max_bytes": True},
        {"max_bytes": 1.5},
        {"max_bytes": 100.0},
        {"max_bytes": "100"},
        {"max_bytes": 10, "turns": False, "prompts": False},
    ],
)
def test_prune_validation_errors(tmp_path: Path, kwargs: dict[str, object]) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    _seed_turn(cache, "t_a", age_days=1)
    with pytest.raises(CacheError):
        cache.prune(now=NOW, **kwargs)  # type: ignore[arg-type]
    assert cache.turn_paths("t_a")[0].exists()


def test_prune_nonexistent_cache_dir_returns_zeros_and_creates_nothing(tmp_path: Path) -> None:
    cache_dir = tmp_path / "does" / "not" / "exist"
    cache = PodgenCache(cache_dir)
    for dry_run in (False, True):
        result = cache.prune(max_age_days=1, max_bytes=0, dry_run=dry_run, now=NOW)
        assert result == CachePruneResult(
            dry_run=dry_run,
            removed_turn_entries=0,
            removed_prompt_entries=0,
            removed_orphan_files=0,
            removed_tmp_files=0,
            removed_bytes=0,
            remaining_turn_entries=0,
            remaining_prompt_entries=0,
            remaining_bytes=0,
        )
    assert not (tmp_path / "does").exists()


def test_prune_default_now_uses_wall_clock(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    wav, meta = cache.turn_paths("t_ancient")
    cache.turns_dir.mkdir(parents=True)
    wav.write_bytes(b"w")
    meta.write_bytes(b"j")
    _set_mtime(wav, 1_000_000.0)
    _set_mtime(meta, 1_000_000.0)
    result = cache.prune(max_age_days=1)
    assert result.removed_turn_entries == 1


def test_prune_failed_unlink_is_logged_and_accounted_honestly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    stuck_wav, stuck_meta = _seed_turn(cache, "t_stuck", age_days=50)  # 110
    other = _seed_turn(cache, "t_other", age_days=40)  # 110
    stuck_meta_path = stuck_meta
    real_unlink = Path.unlink

    def flaky_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self == stuck_meta_path:
            raise PermissionError("denied")
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with caplog.at_level(logging.WARNING, logger="podgen.cache"):
        result = cache.prune(max_age_days=10, now=NOW)

    assert "Failed to remove cache file" in caplog.text
    assert not stuck_wav.exists() and stuck_meta.exists()
    assert not any(p.exists() for p in other)
    # t_stuck is NOT counted as removed (one half survived); only actually-removed bytes count.
    assert result.removed_turn_entries == 1
    assert result.removed_bytes == 100 + 110
    assert result.remaining_turn_entries == 0
    assert result.remaining_bytes == 10
    _assert_matches_stats(cache, result)


def test_prune_size_continues_past_undeletable_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    stuck = _seed_turn(cache, "t_a", age_days=9)
    victim = _seed_turn(cache, "t_b", age_days=8)
    keeper = _seed_turn(cache, "t_c", age_days=1)
    real_unlink = Path.unlink

    def flaky_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self in stuck:
            raise PermissionError("denied")
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    result = cache.prune(max_bytes=220, now=NOW)  # 330 -> must evict; oldest is stuck
    assert all(p.exists() for p in stuck)
    assert not any(p.exists() for p in victim)
    assert all(p.exists() for p in keeper)
    assert result.removed_turn_entries == 1
    assert result.removed_bytes == 110
    assert result.remaining_bytes == 220


def _hit_turn_buffer() -> AudioBuffer:
    return AudioBuffer(samples=np.full((1200, 1), 0.1, dtype=np.float32), sample_rate=24000)


def test_get_turn_hit_touches_both_files_and_corrupt_entry_is_not_touched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    wav, meta = cache.turn_paths("t_hit")
    cache.save_turn("t_hit", _hit_turn_buffer())
    old = NOW - 90 * DAY
    _set_mtime(wav, old)
    _set_mtime(meta, old - 5)

    assert cache.get_turn("t_hit") is not None
    assert wav.stat().st_mtime > old + DAY
    assert meta.stat().st_mtime > old + DAY

    # Corrupt entry: purged exactly as before, never touched into freshness.
    cache.save_turn("t_bad", _hit_turn_buffer())
    bad_wav, bad_meta = cache.turn_paths("t_bad")
    bad_wav.write_bytes(b"not-a-wav-file")
    _set_mtime(bad_wav, old)
    _set_mtime(bad_meta, old)
    assert cache.get_turn("t_bad") is None
    assert not bad_wav.exists() and not bad_meta.exists()

    # Incomplete pair: still purged, remaining half not touched before removal.
    cache.save_turn("t_half", _hit_turn_buffer())
    half_wav, half_meta = cache.turn_paths("t_half")
    half_wav.unlink()
    assert cache.get_turn("t_half") is None
    assert not half_meta.exists()

    # Touch failure must never break a hit.
    _set_mtime(wav, old)

    def failing_utime(*args: object, **kwargs: object) -> None:
        raise PermissionError("no touch")

    monkeypatch.setattr(os, "utime", failing_utime)
    assert cache.get_turn("t_hit") is not None
    assert wav.stat().st_mtime == pytest.approx(old)


def test_get_prompt_path_hit_touches_both_files_and_corrupt_is_not_touched(
    tmp_path: Path,
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    provider = FakeTTSProvider()
    handle = provider.prepare_voice("Alex", VoiceProfile(mode="design", preset="host_male"))
    pt_path = cache.save_prompt("p_hit", handle, provider)
    meta_path = cache.prompts_dir / "p_hit.json"
    old = NOW - 90 * DAY
    _set_mtime(pt_path, old)
    _set_mtime(meta_path, old - 5)

    assert cache.get_prompt_path("p_hit") == pt_path
    assert pt_path.stat().st_mtime > old + DAY
    assert meta_path.stat().st_mtime > old + DAY

    pt_bad = cache.save_prompt("p_bad", handle, provider)
    meta_bad = cache.prompts_dir / "p_bad.json"
    pt_bad.write_text("{corrupt json", encoding="utf-8")
    _set_mtime(pt_bad, old)
    _set_mtime(meta_bad, old)
    assert cache.get_prompt_path("p_bad") is None
    assert not pt_bad.exists() and not meta_bad.exists()


def test_recently_hit_old_entry_survives_age_prune_untouched_older_one_does_not(
    tmp_path: Path,
) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    provider = FakeTTSProvider()
    handle = provider.prepare_voice("Alex", VoiceProfile(mode="design", preset="host_male"))
    for key in ("t_used", "t_unused"):
        cache.save_turn(key, _hit_turn_buffer())
    cache.save_prompt("p_used", handle, provider)
    cache.save_prompt("p_unused", handle, provider)

    old = time.time() - 60 * DAY
    for path in (
        *cache.turn_paths("t_used"),
        *cache.turn_paths("t_unused"),
        cache.prompts_dir / "p_used.pt",
        cache.prompts_dir / "p_used.json",
        cache.prompts_dir / "p_unused.pt",
        cache.prompts_dir / "p_unused.json",
    ):
        _set_mtime(path, old)
    _set_mtime(cache.turn_paths("t_unused")[0], old - 30 * DAY)

    assert cache.get_turn("t_used") is not None  # hit refreshes recency
    assert cache.get_prompt_path("p_used") is not None

    result = cache.prune(max_age_days=30)
    assert result.removed_turn_entries == 1
    assert result.removed_prompt_entries == 1
    assert cache.get_turn("t_used") is not None
    assert cache.get_turn("t_unused") is None
    assert cache.get_prompt_path("p_used") is not None
    assert cache.get_prompt_path("p_unused") is None


def test_prune_result_matches_stats_after_real_prune_with_real_entries(tmp_path: Path) -> None:
    cache = PodgenCache(tmp_path / ".podgen_cache")
    provider = FakeTTSProvider()
    handle = provider.prepare_voice("Alex", VoiceProfile(mode="design", preset="host_male"))
    for i in range(4):
        cache.save_turn(f"turn_{i}", _hit_turn_buffer())
        for path in cache.turn_paths(f"turn_{i}"):
            _set_mtime(path, NOW - (10 - i) * DAY)
    cache.save_prompt("prompt_x", handle, provider)
    for path in (cache.prompts_dir / "prompt_x.pt", cache.prompts_dir / "prompt_x.json"):
        _set_mtime(path, NOW - 5 * DAY)

    one_turn = sum(p.stat().st_size for p in cache.turn_paths("turn_0"))
    result = cache.prune(max_age_days=15, max_bytes=2 * one_turn, now=NOW)
    assert result.removed_prompt_entries == 0
    assert result.removed_turn_entries >= 1
    _assert_matches_stats(cache, result)
