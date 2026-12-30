"""Unit tests for PodcastPipeline, caching recovery, error policies, speed fallback, and chapter split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import podgen
from podgen import (
    AudioExportError,
    FakeTTSProvider,
    PipelineConfig,
    PipelineResult,
    PodcastPipeline,
    ProgressEvent,
    ProviderRegistry,
    SynthesisRequest,
    SynthesizedAudio,
    TTSProvider,
    TTSSynthesisError,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
    parse_script,
)
from podgen.audio.io import load_audio
from podgen.audio.loudness import measure_integrated_lufs
from podgen.tts import derive_anchor_seed, derive_turn_seed


def _make_7_turn_script(
    tmp_path: Path, turn7_text: str = "Seventh turn closing remark today."
) -> Path:
    script = tmp_path / "ep.txt"
    script.write_text(
        "Episode Title: Cache Test Episode\n"
        "\n"
        "@chapter Part One\n"
        "Alex: Welcome back everyone to today's episode about reliable caching and audio pipelines.\n"
        "Ben: Glad to join you today for this walkthrough of multi-speaker voice locking.\n"
        "Alex: Turn three continues the technical overview.\n"
        "Ben: Turn four expands on the storage layout.\n"
        "Alex: Turn five checks deterministic seeds.\n"
        "Ben: Turn six verifies speed stability.\n"
        f"Alex: {turn7_text}\n",
        encoding="utf-8",
    )
    return script


class _ConfigurableTestDouble:
    """Custom TTSProvider test double supporting non-native speed and selective turn failures."""

    def __init__(
        self,
        *,
        supports_native_speed: bool = True,
        fail_indices: set[int] | None = None,
        fail_all: bool = False,
        fail_exception: Exception | None = None,
    ) -> None:
        self._supports_native_speed = supports_native_speed
        self._fail_indices = fail_indices or set()
        self._fail_all = fail_all
        self._fail_exception = fail_exception
        self.synth_requests: list[SynthesisRequest] = []
        self.call_idx = 0
        self.closed = False

    @property
    def name(self) -> str:
        return "custom_double"

    @property
    def supports_native_speed(self) -> bool:
        return self._supports_native_speed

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
        cached_anchor_audio: tuple[np.ndarray[Any, np.dtype[np.float32]], int] | None = None,
    ) -> VoiceHandle:
        _ = (anchor_text, anchor_language, anchor_seed, cached_prompt_path, cached_anchor_audio)
        return VoiceHandle(
            speaker=speaker,
            provider_name=self.name,
            prompt_key=f"double:{speaker}",
            mode=profile.mode,
            payload={"speaker": speaker},
        )

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        _ = voice_handle
        idx = self.call_idx
        self.call_idx += 1
        self.synth_requests.append(request)
        if self._fail_all or idx in self._fail_indices:
            if self._fail_exception is not None:
                raise self._fail_exception
            raise TTSSynthesisError(f"Simulated synthesis failure at call {idx}")
        t = np.arange(24000, dtype=np.float64) / 24000.0
        samples = (0.15 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        return SynthesizedAudio(samples=samples, sample_rate=24000)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{handle.speaker}\n", encoding="utf-8")

    def list_presets(self) -> dict[str, VoicePreset]:
        return {}

    def close(self) -> None:
        self.closed = True


def test_public_api_exports_and_pipeline_smoke(tmp_path: Path) -> None:
    expected_attrs = (
        "PodcastPipeline",
        "PipelineConfig",
        "PipelineResult",
        "PodgenCache",
        "ScriptParser",
        "ParsedScript",
        "ScriptTurn",
        "ChapterMarker",
        "EpisodeMetadata",
        "VoiceProfile",
        "VoicePreset",
        "VoiceHandle",
        "SynthesisRequest",
        "SynthesizedAudio",
        "ValidationIssue",
        "ValidationReport",
        "TurnError",
        "ProgressEvent",
        "ProgressCallback",
        "AudioBuffer",
        "TTSProvider",
        "OmniVoiceProvider",
        "FakeTTSProvider",
        "ProviderRegistry",
        "PodgenError",
    )
    for attr in expected_attrs:
        assert hasattr(podgen, attr)
        assert attr in podgen.__all__

    script = _make_7_turn_script(tmp_path)
    out = tmp_path / "out.wav"
    events: list[ProgressEvent] = []
    provider = FakeTTSProvider()
    assert isinstance(provider, TTSProvider)

    pipeline = PodcastPipeline(
        PipelineConfig(
            output_path=out,
            cache_dir=tmp_path / ".podgen_cache",
            seed=42,
        ),
        provider=provider,
        progress_callback=events.append,
    )
    result = pipeline.run(script)
    assert isinstance(result, PipelineResult)
    assert result.output_path == out
    assert out.is_file()
    assert result.sample_rate == 24000
    assert result.channels == 1
    assert -19.8 <= result.integrated_lufs <= -18.2
    assert result.true_peak_dbtp <= -1.0
    assert result.cache_hits == 0
    assert result.cache_misses == 7
    stages = {ev.stage for ev in events}
    assert stages == {"validate", "voices", "synthesize", "mix", "master", "export"}


def test_cache_identical_rerun_turn7_edit_and_missing_pt_recovery(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    script = _make_7_turn_script(tmp_path)

    # Run 1
    p1 = FakeTTSProvider()
    res1 = PodcastPipeline(p1).run(
        script,
        PipelineConfig(output_path=tmp_path / "run1.wav", cache_dir=cache_dir, seed=7),
    )
    assert res1.cache_hits == 0
    assert res1.cache_misses == 7
    # Tier 1 anchors for Alex (turn 0) & Ben (turn 1) reused without double synthesis:
    # 5 remaining turns synthesized directly + 2 anchors inside prepare_voice.
    assert len(p1.prepare_voice_calls) == 2
    assert len(p1.synthesize_calls) == 5

    # Run 2 (identical): 0 prepare_voice and 0 synthesize calls
    p2 = FakeTTSProvider()
    res2 = PodcastPipeline(p2).run(
        script,
        PipelineConfig(output_path=tmp_path / "run2.wav", cache_dir=cache_dir, seed=7),
    )
    assert res2.cache_hits == 7
    assert res2.cache_misses == 0
    assert len(p2.prepare_voice_calls) == 0
    assert len(p2.synthesize_calls) == 0

    # Run 3 (Turn 7 edited): 1 synthesize call, 0 anchor regenerations (uses cached .pt)
    script_edit = _make_7_turn_script(tmp_path, turn7_text="Edited seventh turn text.")
    p3 = FakeTTSProvider()
    res3 = PodcastPipeline(p3).run(
        script_edit,
        PipelineConfig(output_path=tmp_path / "run3.wav", cache_dir=cache_dir, seed=7),
    )
    assert res3.cache_hits == 6
    assert res3.cache_misses == 1
    assert len(p3.prepare_voice_calls) == 1
    assert p3.prepare_voice_calls[0]["cached_prompt_path"] is not None
    assert len(p3.synthesize_calls) == 1

    # Run 4 (delete .pt prompts + edit Turn 7 again): recovers prompt from cached Turn-1 WAV!
    for pt_file in (cache_dir / "prompts").glob("*.pt"):
        pt_file.unlink()
    script_edit2 = _make_7_turn_script(tmp_path, turn7_text="Another seventh turn variation.")
    p4 = FakeTTSProvider()
    res4 = PodcastPipeline(p4).run(
        script_edit2,
        PipelineConfig(output_path=tmp_path / "run4.wav", cache_dir=cache_dir, seed=7),
    )
    assert res4.cache_hits == 6
    assert res4.cache_misses == 1
    assert len(p4.prepare_voice_calls) == 1
    assert p4.prepare_voice_calls[0]["cached_prompt_path"] is None
    assert p4.prepare_voice_calls[0]["has_cached_anchor_audio"] is True
    assert len(p4.synthesize_calls) == 1
    assert list((cache_dir / "prompts").glob("*.pt"))


def test_turn0_insertion_preserves_turns_1_to_n_seeds_and_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    voices = {
        "Maya": VoiceProfile(mode="design", preset="elder_narrator"),
        "Alex": VoiceProfile(mode="design", preset="host_male"),
        "Ben": VoiceProfile(mode="design", preset="cohost_female"),
    }
    script1 = tmp_path / "s1.txt"
    script1.write_text(
        "Alex: First calibration sentence with enough words for a clean Tier 1 anchor.\n"
        "Ben: Second speaker calibration sentence with enough words for a clean Tier 1 anchor.\n"
        "Ben: Follow up point from Ben.\n",
        encoding="utf-8",
    )
    p1 = FakeTTSProvider()
    res1 = PodcastPipeline(p1).run(
        script1,
        PipelineConfig(
            output_path=tmp_path / "out1.wav",
            cache_dir=cache_dir,
            seed=99,
            voices=voices,
        ),
    )
    assert res1.cache_misses == 3

    # Insert Turn 0 for a new speaker "Maya" so Alex & Ben keep exact content-stable seeds & cache!
    script2 = tmp_path / "s2.txt"
    script2.write_text(
        "Maya: Introducing today's episode with a clean opening calibration sentence.\n"
        "Alex: First calibration sentence with enough words for a clean Tier 1 anchor.\n"
        "Ben: Second speaker calibration sentence with enough words for a clean Tier 1 anchor.\n"
        "Ben: Follow up point from Ben.\n",
        encoding="utf-8",
    )
    p2 = FakeTTSProvider()
    res2 = PodcastPipeline(p2).run(
        script2,
        PipelineConfig(
            output_path=tmp_path / "out2.wav",
            cache_dir=cache_dir,
            seed=99,
            voices=voices,
        ),
    )
    assert res2.cache_hits == 3
    assert res2.cache_misses == 1
    assert len(p2.prepare_voice_calls) == 1
    assert p2.prepare_voice_calls[0]["speaker"] == "Maya"


def test_ref_audio_edit_invalidates_clone_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    ref_wav = tmp_path / "ref.wav"
    t = np.arange(24000 * 2, dtype=np.float64) / 24000.0
    sf.write(str(ref_wav), (0.2 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32), 24000)

    script = tmp_path / "clone.txt"
    script.write_text("Alex: Testing voice clone cache invalidation.\n", encoding="utf-8")
    cfg = PipelineConfig(
        output_path=tmp_path / "out.wav",
        cache_dir=cache_dir,
        voices={"Alex": VoiceProfile(mode="clone", ref_audio=ref_wav, ref_text="Sample ref.")},
    )

    p1 = FakeTTSProvider()
    r1 = PodcastPipeline(p1).run(script, cfg)
    assert r1.cache_misses == 1

    # Modify ref_audio bytes -> cache must bust
    sf.write(str(ref_wav), (0.2 * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32), 24000)
    p2 = FakeTTSProvider()
    r2 = PodcastPipeline(p2).run(script, cfg)
    assert r2.cache_hits == 0
    assert r2.cache_misses == 1


def test_on_error_policies_fail_skip_silence_and_all_fail(tmp_path: Path) -> None:
    script = tmp_path / "err.txt"
    script.write_text(
        "Alex: First turn succeeds cleanly.\n"
        "Ben: Second turn fails during synthesis.\n"
        "Alex: Third turn also succeeds cleanly.\n",
        encoding="utf-8",
    )

    # fail policy aborts immediately and does not write output
    fail_out = tmp_path / "fail.wav"
    with pytest.raises(TTSSynthesisError, match="Simulated synthesis failure"):
        PodcastPipeline(_ConfigurableTestDouble(fail_indices={1})).run(
            script,
            PipelineConfig(output_path=fail_out, no_cache=True, on_error="fail"),
        )
    assert not fail_out.exists()

    # skip policy omits failing turn
    skip_out = tmp_path / "skip.wav"
    skip_res = PodcastPipeline(_ConfigurableTestDouble(fail_indices={1})).run(
        script,
        PipelineConfig(output_path=skip_out, no_cache=True, on_error="skip"),
    )
    assert skip_out.is_file()
    assert len(skip_res.errors) == 1
    assert skip_res.errors[0].turn_index == 1
    assert skip_res.duration_s < 3.5

    # silence policy inserts 2.0 s placeholder, never caches it, and keeps LUFS unmuted
    cache_dir = tmp_path / ".podgen_cache"
    sil_out = tmp_path / "silence.wav"
    sil_res = PodcastPipeline(_ConfigurableTestDouble(fail_indices={1})).run(
        script,
        PipelineConfig(output_path=sil_out, cache_dir=cache_dir, on_error="silence"),
    )
    assert sil_out.is_file()
    assert len(sil_res.errors) == 1
    assert sil_res.duration_s >= 3.8
    assert -19.8 <= sil_res.integrated_lufs <= -18.2
    # Turn 1 failure placeholder was NOT cached -> only 2 turn WAVs in cache
    assert len(list((cache_dir / "turns").glob("*.wav"))) == 2

    # All turns fail under skip or silence raises TTSSynthesisError
    for policy in ("skip", "silence"):
        with pytest.raises(TTSSynthesisError, match="All 3 dialogue turns failed"):
            PodcastPipeline(_ConfigurableTestDouble(fail_all=True)).run(
                script,
                PipelineConfig(
                    output_path=tmp_path / f"all_{policy}.wav",
                    no_cache=True,
                    on_error=policy,
                ),
            )


def test_speed_fallback_only_when_supports_native_speed_false(tmp_path: Path) -> None:
    script = tmp_path / "spd.txt"
    script.write_text(
        "@speed 2.0\nAlex: Testing speed handling across native and fallback providers.\n",
        encoding="utf-8",
    )

    non_native = _ConfigurableTestDouble(supports_native_speed=False)
    res_non = PodcastPipeline(non_native).run(
        script,
        PipelineConfig(output_path=tmp_path / "non_native.wav", no_cache=True),
    )
    assert non_native.synth_requests[0].speed == pytest.approx(1.0)
    assert 0.40 <= res_non.duration_s <= 0.65

    native = _ConfigurableTestDouble(supports_native_speed=True)
    res_nat = PodcastPipeline(native).run(
        script,
        PipelineConfig(output_path=tmp_path / "native.wav", no_cache=True),
    )
    assert native.synth_requests[0].speed == pytest.approx(2.0)
    # _ConfigurableTestDouble ignores speed and always emits 1.0s; verify pipeline did NOT apply time_stretch
    assert res_nat.duration_s == pytest.approx(1.0, abs=0.05)


def test_chapter_split_collision_proof_emoji_no_chapters_and_duration_parity(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Pre-chapter opening + duplicate chapter title + emoji title + long >48-char title
    script = tmp_path / "chapters.txt"
    script.write_text(
        "Alex: Pre-chapter opening remarks before chapter one starts.\n"
        "@chapter Intro\n"
        "Ben: Inside first chapter titled Intro.\n"
        "@chapter Intro\n"
        "Alex: Inside duplicate chapter also titled Intro.\n"
        "@chapter 🎉🔥\n"
        "Ben: Inside emoji chapter falling back to chapter slug.\n"
        "@chapter " + ("Very Long Chapter Title Segment " * 3) + "\n"
        "Alex: Final chapter content.\n",
        encoding="utf-8",
    )
    main_out = tmp_path / "ep.wav"
    res = PodcastPipeline(FakeTTSProvider()).run(
        script,
        PipelineConfig(output_path=main_out, no_cache=True, chapter_split=True),
    )
    assert len(res.chapter_files) == 5
    names = [p.name for p in res.chapter_files]
    assert names[0] == "ep_00_opening.wav"
    assert names[1] == "ep_01_intro.wav"
    assert names[2] == "ep_02_intro.wav"
    assert names[3] == "ep_03_chapter.wav"
    assert names[4].startswith("ep_04_")
    assert len(names[4].removeprefix("ep_04_").removesuffix(".wav")) <= 48
    assert all(p.is_file() for p in res.chapter_files)

    split_sum = sum(load_audio(p).duration_s for p in res.chapter_files)
    assert abs(split_sum - res.duration_s) <= 0.15

    # No chapters declared -> warning + 01_episode
    no_chap = tmp_path / "noch.txt"
    no_chap.write_text("Alex: Simple single turn with no chapter markers.\n", encoding="utf-8")
    with caplog.at_level("WARNING", logger="podgen.pipeline"):
        res_nc = PodcastPipeline(FakeTTSProvider()).run(
            no_chap,
            PipelineConfig(output_path=tmp_path / "plain.wav", no_cache=True, chapter_split=True),
        )
    assert [p.name for p in res_nc.chapter_files] == ["plain_01_episode.wav"]
    assert "No chapters declared" in caplog.text


def test_save_voices_dir_and_profile_reuse_and_provider_close(tmp_path: Path) -> None:
    voices_dir = tmp_path / "saved_voices"
    script = tmp_path / "v.txt"
    script.write_text(
        "Alex: First speaker voice export and profile reuse test sentence.\n",
        encoding="utf-8",
    )

    res1 = PodcastPipeline(FakeTTSProvider()).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "out1.wav",
            cache_dir=tmp_path / ".cache",
            save_voices_dir=voices_dir,
            voices={"Alex": VoiceProfile(mode="design", preset="elder_narrator")},
        ),
    )
    assert "Alex" in res1.saved_voice_profiles
    pt_path = res1.saved_voice_profiles["Alex"]
    assert pt_path.is_file()

    # Reuse via mode="profile" on an unrelated script
    script2 = tmp_path / "v2.txt"
    script2.write_text(
        "Alex: Reusing saved elder narrator profile on new text.\n", encoding="utf-8"
    )
    res2 = PodcastPipeline(FakeTTSProvider()).run(
        script2,
        PipelineConfig(
            output_path=tmp_path / "out2.wav",
            no_cache=True,
            voices={"Alex": VoiceProfile(mode="profile", profile_path=pt_path)},
        ),
    )
    assert res2.output_path.is_file()

    # Registry-created provider ALWAYS closes even if synthesis fails
    failing_double = _ConfigurableTestDouble(fail_all=True)

    class _DoubleInstanceProvider(_ConfigurableTestDouble):
        def __init__(self, **_: Any) -> None:
            super().__init__(fail_all=True)
            created_instances.append(self)

    created_instances: list[_DoubleInstanceProvider] = []
    registry = ProviderRegistry(load_entry_points=False)
    registry.register("failing", _DoubleInstanceProvider)
    _ = failing_double

    with pytest.raises(TTSSynthesisError):
        PodcastPipeline(registry=registry).run(
            script,
            PipelineConfig(output_path=tmp_path / "fail.wav", provider="failing", no_cache=True),
        )
    assert len(created_instances) == 1
    assert created_instances[0].closed is True


def test_pipeline_config_none_fields_do_not_clobber_frontmatter(tmp_path: Path) -> None:
    script = tmp_path / "fm.md"
    script.write_text(
        "---\n"
        "title: FM Show\n"
        "target_lufs: -18.0\n"
        "speed: 1.4\n"
        "---\n"
        "Alex: Testing that omitted PipelineConfig fields preserve frontmatter.\n",
        encoding="utf-8",
    )
    provider = FakeTTSProvider()
    res = PodcastPipeline(provider).run(
        script,
        PipelineConfig(output_path=tmp_path / "fm.wav", no_cache=True),
    )
    assert abs(measure_integrated_lufs(load_audio(res.output_path)) - (-18.0)) <= 0.8
    # Tier 1 anchor reused only when speed == 1.0, so speed=1.4 runs synthesize with speed=1.4!
    assert provider.synthesize_calls[-1]["speed"] == pytest.approx(1.4)


def test_fail_fast_missing_output_extension_with_dot_dir_and_parsed_script_generate(
    tmp_path: Path,
) -> None:
    script = tmp_path / "ep.txt"
    script.write_text(
        "Alex: Testing early output validation and ParsedScript input.\n", encoding="utf-8"
    )

    dot_dir = tmp_path / "v2.0.output"
    dot_dir.mkdir()
    provider = FakeTTSProvider()
    with pytest.raises(AudioExportError, match="file extension"):
        PodcastPipeline(provider).run(
            script,
            PipelineConfig(output_path=dot_dir / "episode_no_ext", no_cache=True),
        )
    assert len(provider.prepare_voice_calls) == 0
    assert len(provider.synthesize_calls) == 0

    parsed = parse_script(script)
    out_wav = dot_dir / "episode.wav"
    res = PodcastPipeline(provider).generate(
        parsed,
        PipelineConfig(output_path=out_wav, no_cache=True),
    )
    assert res.output_path == out_wav
    assert out_wav.is_file()


def test_chapter_split_with_intro_and_outro_preserves_full_duration(tmp_path: Path) -> None:
    sr = 44100
    t_music = np.arange(sr * 3, dtype=np.float64) / float(sr)
    bed = np.tile((0.2 * np.sin(2.0 * np.pi * 440.0 * t_music)).astype(np.float32)[:, None], (1, 2))
    intro_wav = tmp_path / "intro.wav"
    outro_wav = tmp_path / "outro.wav"
    sf.write(str(intro_wav), bed, sr)
    sf.write(str(outro_wav), bed, sr)

    script = tmp_path / "split_music.txt"
    script.write_text(
        "Alex: Opening remarks before chapter one.\n"
        "@chapter Chapter One\n"
        "Ben: Main topic discussion.\n"
        "@chapter Chapter Two\n"
        "Alex: Closing remarks before outro.\n",
        encoding="utf-8",
    )
    out_wav = tmp_path / "episode.wav"
    res = PodcastPipeline(FakeTTSProvider()).run(
        script,
        PipelineConfig(
            output_path=out_wav,
            intro_music=intro_wav,
            outro_music=outro_wav,
            chapter_split=True,
            no_cache=True,
        ),
    )
    assert len(res.chapter_files) == 3
    split_sum = sum(load_audio(p).duration_s for p in res.chapter_files)
    assert abs(split_sum - res.duration_s) <= 0.05


def test_save_voices_dir_creates_directory_before_provider_save_handle(tmp_path: Path) -> None:
    class _NoMkdirProvider(_ConfigurableTestDouble):
        def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
            path.write_text(f"{handle.speaker}\n", encoding="utf-8")

    voices_dir = tmp_path / "nested" / "voices_out"
    assert not voices_dir.exists()
    script = tmp_path / "s.txt"
    script.write_text(
        "Alex: Testing directory creation for saved voice handles.\n", encoding="utf-8"
    )

    res = PodcastPipeline(_NoMkdirProvider()).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "out.wav",
            save_voices_dir=voices_dir,
            no_cache=True,
        ),
    )
    assert (voices_dir / "Alex.pt").is_file()
    assert res.saved_voice_profiles["Alex"] == voices_dir / "Alex.pt"


def test_no_denoise_propagates_to_prepare_voice_and_reuses_tier1_anchor(tmp_path: Path) -> None:
    from podgen import OmniVoiceProvider

    class _AnchorSpyModel:
        sampling_rate = 24000
        device = "cpu"

        def __init__(self) -> None:
            self.generate_calls: list[dict[str, Any]] = []
            self.prompt_calls: int = 0

        def supported_language_ids(self) -> set[str]:
            return {"en"}

        def supported_language_names(self) -> set[str]:
            return {"english"}

        def create_voice_clone_prompt(
            self,
            ref_audio: Any,
            ref_text: str | None = None,
            preprocess_prompt: bool = True,
        ) -> Any:
            _ = (ref_audio, ref_text, preprocess_prompt)
            self.prompt_calls += 1
            return {"prompt": "ok"}

        def generate(self, text: str | list[str], **kwargs: Any) -> list[np.ndarray]:
            self.generate_calls.append({"text": text, **kwargs})
            t = np.arange(48000, dtype=np.float64) / 24000.0
            return [(0.15 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)]

    script = tmp_path / "dn.txt"
    script.write_text(
        "Alex: This opening sentence has twelve clean words for Tier one anchor selection.\n",
        encoding="utf-8",
    )

    model = _AnchorSpyModel()
    res = PodcastPipeline(OmniVoiceProvider(model=model)).run(
        script,
        PipelineConfig(output_path=tmp_path / "dn.wav", denoise=False, no_cache=True),
    )
    assert res.output_path.is_file()
    assert model.prompt_calls == 1
    assert len(model.generate_calls) == 1
    assert model.generate_calls[0]["denoise"] is False


def test_chapter_split_empty_chapters_padded_valid_flac_and_duration_parity(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    script = tmp_path / "empty_chapters.txt"
    script.write_text(
        "@chapter EmptyFirst\n"
        "Alex: Fail this turn so chapter one is empty.\n"
        "@chapter RealSecond\n"
        "Ben: Second chapter succeeds with valid spoken audio.\n"
        "@chapter TrailingEmpty\n",
        encoding="utf-8",
    )
    out_flac = tmp_path / "ep.flac"
    with caplog.at_level("WARNING", logger="podgen.pipeline"):
        res = PodcastPipeline(_ConfigurableTestDouble(fail_indices={0})).run(
            script,
            PipelineConfig(
                output_path=out_flac,
                on_error="skip",
                chapter_split=True,
                no_cache=True,
            ),
        )
    assert len(res.chapter_files) == len(res.chapters) == 3
    for ch_path in res.chapter_files:
        assert ch_path.is_file()
        assert ch_path.stat().st_size > 0
        loaded = load_audio(ch_path)
        assert loaded.num_frames > 0
    split_sum = sum(load_audio(p).duration_s for p in res.chapter_files)
    assert abs(split_sum - res.duration_s) <= 0.15
    assert "has 0 frames; padding 10ms silence" in caplog.text


def test_prepare_voice_runtime_error_caught_under_on_error_silence(tmp_path: Path) -> None:
    class _PrepareFailProvider(_ConfigurableTestDouble):
        def prepare_voice(
            self,
            speaker: str,
            profile: VoiceProfile,
            *,
            anchor_text: str | None = None,
            anchor_language: str | None = None,
            anchor_seed: int | None = None,
            cached_prompt_path: Path | None = None,
            cached_anchor_audio: tuple[np.ndarray[Any, np.dtype[np.float32]], int] | None = None,
        ) -> VoiceHandle:
            if speaker == "Alex":
                raise RuntimeError("Simulated runtime error during anchor prep")
            return super().prepare_voice(
                speaker,
                profile,
                anchor_text=anchor_text,
                anchor_language=anchor_language,
                anchor_seed=anchor_seed,
                cached_prompt_path=cached_prompt_path,
                cached_anchor_audio=cached_anchor_audio,
            )

    script = tmp_path / "prep_err.txt"
    script.write_text(
        "Alex: First turn fails in prepare voice.\nBen: Second turn succeeds cleanly.\n",
        encoding="utf-8",
    )
    provider = _PrepareFailProvider()
    res = PodcastPipeline(provider).run(
        script,
        PipelineConfig(output_path=tmp_path / "prep.wav", on_error="silence", no_cache=True),
    )
    assert res.output_path.is_file()
    assert len(res.errors) == 1
    assert res.errors[0].speaker == "Alex"
    assert res.errors[0].error_type == "RuntimeError"
    assert [req.speaker for req in provider.synth_requests] == ["Ben"]


def test_prepare_voice_failure_never_calls_synthesize_or_caches_under_skip_and_silence(
    tmp_path: Path,
) -> None:
    class _LenientPrepareFailProvider(_ConfigurableTestDouble):
        """Provider whose synthesize() succeeds even if voice_handle is None."""

        def __init__(self, *, fail_speakers: set[str]) -> None:
            super().__init__()
            self._fail_speakers = fail_speakers
            self.received_handles: list[VoiceHandle | None] = []

        def prepare_voice(
            self,
            speaker: str,
            profile: VoiceProfile,
            *,
            anchor_text: str | None = None,
            anchor_language: str | None = None,
            anchor_seed: int | None = None,
            cached_prompt_path: Path | None = None,
            cached_anchor_audio: tuple[np.ndarray[Any, np.dtype[np.float32]], int] | None = None,
        ) -> VoiceHandle:
            if speaker in self._fail_speakers:
                raise TTSSynthesisError(f"Simulated prepare_voice failure for {speaker}")
            return super().prepare_voice(
                speaker,
                profile,
                anchor_text=anchor_text,
                anchor_language=anchor_language,
                anchor_seed=anchor_seed,
                cached_prompt_path=cached_prompt_path,
                cached_anchor_audio=cached_anchor_audio,
            )

        def synthesize(
            self,
            request: SynthesisRequest,
            voice_handle: VoiceHandle | None = None,
        ) -> SynthesizedAudio:
            self.received_handles.append(voice_handle)
            return super().synthesize(request, voice_handle)

    script = tmp_path / "prep_policy.txt"
    script.write_text(
        "Alex: Turn zero by failing speaker.\n"
        "Ben: Turn one by healthy speaker.\n"
        "Alex: Turn two also by failing speaker.\n",
        encoding="utf-8",
    )

    # 1. on_error="silence": never calls synthesize() for Alex, never caches fallback, records TurnError.
    cache_dir = tmp_path / ".podgen_cache"
    sil_provider = _LenientPrepareFailProvider(fail_speakers={"Alex"})
    sil_res = PodcastPipeline(sil_provider).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "prep_silence.wav",
            cache_dir=cache_dir,
            on_error="silence",
        ),
    )
    assert sil_res.output_path.is_file()
    assert [req.speaker for req in sil_provider.synth_requests] == ["Ben"]
    assert all(h is not None for h in sil_provider.received_handles)
    assert [(err.turn_index, err.speaker, err.error_type) for err in sil_res.errors] == [
        (0, "Alex", "TTSSynthesisError"),
        (2, "Alex", "TTSSynthesisError"),
    ]
    assert sil_res.duration_s >= 4.5  # two 2.0s silence placeholders + 1.0s Ben audio
    assert len(list((cache_dir / "turns").glob("*.wav"))) == 1

    # Re-running with a healthy provider confirms failed Alex turns were NOT cached.
    healthy_provider = _ConfigurableTestDouble()
    rerun_res = PodcastPipeline(healthy_provider).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "prep_rerun.wav",
            cache_dir=cache_dir,
            on_error="fail",
        ),
    )
    assert rerun_res.cache_hits == 1
    assert rerun_res.cache_misses == 2
    assert [req.speaker for req in healthy_provider.synth_requests] == ["Alex", "Alex"]

    # 2. on_error="skip": never calls synthesize() for Alex, omits failing turns.
    skip_provider = _LenientPrepareFailProvider(fail_speakers={"Alex"})
    skip_res = PodcastPipeline(skip_provider).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "prep_skip.wav",
            no_cache=True,
            on_error="skip",
        ),
    )
    assert skip_res.output_path.is_file()
    assert [req.speaker for req in skip_provider.synth_requests] == ["Ben"]
    assert [(err.turn_index, err.speaker) for err in skip_res.errors] == [
        (0, "Alex"),
        (2, "Alex"),
    ]
    assert skip_res.duration_s < 2.0

    # 3. If every turn's speaker fails prepare_voice(), all-fail aborts under skip & silence.
    all_fail_script = tmp_path / "all_prep_fail.txt"
    all_fail_script.write_text(
        "Alex: Turn zero fails prepare.\nAlex: Turn one also fails prepare.\n",
        encoding="utf-8",
    )
    for policy in ("skip", "silence"):
        all_fail_provider = _LenientPrepareFailProvider(fail_speakers={"Alex"})
        with pytest.raises(TTSSynthesisError, match="All 2 dialogue turns failed"):
            PodcastPipeline(all_fail_provider).run(
                all_fail_script,
                PipelineConfig(
                    output_path=tmp_path / f"all_prep_{policy}.wav",
                    no_cache=True,
                    on_error=policy,
                ),
            )
        assert len(all_fail_provider.synth_requests) == 0


def test_voice_profile_seed_drives_anchor_and_turn_seeds_and_invalidates_both_caches(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    script = tmp_path / "speaker_seeds.txt"
    script.write_text(
        "Alex: Opening calibration sentence with enough words for Tier one anchor selection.\n"
        "Ben: Second speaker calibration sentence with enough words for Tier one anchor selection.\n"
        "Alex: Follow up turn from Alex.\n"
        "Ben: Follow up turn from Ben.\n",
        encoding="utf-8",
    )

    voices_v1 = {
        "Alex": VoiceProfile(mode="design", preset="host_male", seed=101),
        "Ben": VoiceProfile(mode="design", preset="cohost_female", seed=202),
    }

    # Run 1: PipelineConfig.seed is None, yet per-speaker VoiceProfile.seed derives both seeds.
    p1 = FakeTTSProvider()
    res1 = PodcastPipeline(p1).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "seed_v1.wav",
            cache_dir=cache_dir,
            seed=None,
            voices=voices_v1,
        ),
    )
    assert res1.cache_hits == 0
    assert res1.cache_misses == 4
    prep_by_spk_1 = {call["speaker"]: call for call in p1.prepare_voice_calls}
    assert prep_by_spk_1["Alex"]["anchor_seed"] == derive_anchor_seed(101, "Alex")
    assert prep_by_spk_1["Ben"]["anchor_seed"] == derive_anchor_seed(202, "Ben")

    synth_by_spk_1 = {call["speaker"]: call for call in p1.synthesize_calls}
    assert synth_by_spk_1["Alex"]["seed"] == derive_turn_seed(
        101, "Alex", "Follow up turn from Alex.", 0
    )
    assert synth_by_spk_1["Ben"]["seed"] == derive_turn_seed(
        202, "Ben", "Follow up turn from Ben.", 0
    )

    # Run 2: Identical configuration hits 100% cache at both levels.
    p2 = FakeTTSProvider()
    res2 = PodcastPipeline(p2).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "seed_v1_again.wav",
            cache_dir=cache_dir,
            seed=None,
            voices=voices_v1,
        ),
    )
    assert res2.cache_hits == 4
    assert res2.cache_misses == 0
    assert len(p2.prepare_voice_calls) == 0
    assert len(p2.synthesize_calls) == 0

    # Run 3: Changing only Alex's VoiceProfile.seed invalidates Alex's prompt & turn caches, not Ben's.
    voices_v2 = {
        "Alex": VoiceProfile(mode="design", preset="host_male", seed=999),
        "Ben": VoiceProfile(mode="design", preset="cohost_female", seed=202),
    }
    p3 = FakeTTSProvider()
    res3 = PodcastPipeline(p3).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "seed_v2.wav",
            cache_dir=cache_dir,
            seed=None,
            voices=voices_v2,
        ),
    )
    assert res3.cache_hits == 2
    assert res3.cache_misses == 2
    assert len(p3.prepare_voice_calls) == 1
    assert p3.prepare_voice_calls[0]["speaker"] == "Alex"
    assert p3.prepare_voice_calls[0]["cached_prompt_path"] is None
    assert p3.prepare_voice_calls[0]["anchor_seed"] == derive_anchor_seed(999, "Alex")
    assert len(p3.synthesize_calls) == 1
    assert p3.synthesize_calls[0]["speaker"] == "Alex"
    assert p3.synthesize_calls[0]["seed"] == derive_turn_seed(
        999, "Alex", "Follow up turn from Alex.", 0
    )

    # Run 4: VoiceProfile.seed overrides PipelineConfig.seed while unset speakers inherit global seed.
    voices_mixed = {
        "Alex": VoiceProfile(mode="design", preset="host_male", seed=777),
        "Ben": VoiceProfile(mode="design", preset="cohost_female", seed=None),
    }
    p4 = FakeTTSProvider()
    PodcastPipeline(p4).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "seed_mixed.wav",
            no_cache=True,
            seed=555,
            voices=voices_mixed,
        ),
    )
    prep_by_spk_4 = {call["speaker"]: call for call in p4.prepare_voice_calls}
    assert prep_by_spk_4["Alex"]["anchor_seed"] == derive_anchor_seed(777, "Alex")
    assert prep_by_spk_4["Ben"]["anchor_seed"] == derive_anchor_seed(555, "Ben")
    synth_by_spk_4 = {call["speaker"]: call for call in p4.synthesize_calls}
    assert synth_by_spk_4["Alex"]["seed"] == derive_turn_seed(
        777, "Alex", "Follow up turn from Alex.", 0
    )
    assert synth_by_spk_4["Ben"]["seed"] == derive_turn_seed(
        555, "Ben", "Follow up turn from Ben.", 0
    )


def test_validation_error_classification_by_structured_issue(tmp_path: Path) -> None:
    # A missing music file whose filename contains "voice" must raise ScriptParseError, not VoiceValidationError.
    music_script = tmp_path / "music_voice_name.txt"
    music_script.write_text(
        "Intro Music: voice_over_intro.wav\n\nAlex: Hello from the show.\n",
        encoding="utf-8",
    )
    with pytest.raises(podgen.ScriptParseError, match="intro_music"):
        PodcastPipeline(FakeTTSProvider()).run(
            music_script,
            PipelineConfig(output_path=tmp_path / "out.wav", no_cache=True),
        )

    # A script with NO_TURNS and an unrelated missing voice asset still raises ScriptParseError for NO_TURNS.
    empty_script = tmp_path / "empty_with_voice.md"
    empty_script.write_text(
        "---\n"
        "voices:\n"
        "  Alex:\n"
        "    mode: profile\n"
        "    profile_path: missing_alex.pt\n"
        "---\n"
        "@chapter Empty\n",
        encoding="utf-8",
    )
    with pytest.raises(podgen.ScriptParseError, match="no dialogue turns"):
        PodcastPipeline(FakeTTSProvider()).run(
            empty_script,
            PipelineConfig(output_path=tmp_path / "out2.wav", no_cache=True),
        )

    # Missing speaker reference audio raises VoiceValidationError.
    voice_script = tmp_path / "missing_ref.md"
    voice_script.write_text(
        "---\n"
        "voices:\n"
        "  Alex:\n"
        "    mode: clone\n"
        "    ref_audio: missing_ref.wav\n"
        "---\n"
        "Alex: Hello world.\n",
        encoding="utf-8",
    )
    with pytest.raises(podgen.VoiceValidationError, match="reference audio"):
        PodcastPipeline(FakeTTSProvider()).run(
            voice_script,
            PipelineConfig(output_path=tmp_path / "out3.wav", no_cache=True),
        )


def test_pipeline_transcripts_show_notes_and_cache_hit_timing_parity(tmp_path: Path) -> None:
    import json as json_mod

    intro_wav = tmp_path / "intro.wav"
    sr = 24000
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    sf.write(intro_wav, (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr)

    script = tmp_path / "ep.md"
    script.write_text(
        "---\n"
        "title: Transcript Pipeline Episode\n"
        "show: PodGen Radio\n"
        "author: Studio Host\n"
        "date: 2026-12-29\n"
        "description: Verifying sample-accurate transcripts and show notes.\n"
        f"intro_music: {intro_wav.name}\n"
        "---\n"
        "@chapter Welcome\n"
        "Alex: Hello everyone and welcome [B EY1 S] to the show today!\n"
        "@pause 0.5s\n"
        "@chapter Deep Dive\n"
        "Ben: Glad to be here [laughter] discussing sample accurate audio timelines.\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / ".cache"
    out_wav = tmp_path / "episode.wav"
    notes_md = tmp_path / "episode_notes.md"

    res1 = PodcastPipeline(FakeTTSProvider()).run(
        script,
        PipelineConfig(
            output_path=out_wav,
            cache_dir=cache_dir,
            transcript_formats=("vtt", "srt", "json", "md"),
            show_notes_path=notes_md,
        ),
    )

    assert len(res1.turns) == 2
    assert res1.turns[0].turn_index == 0
    assert res1.turns[1].turn_index == 1
    # Intro music shifts turn 0 start past 0.0s.
    assert res1.turns[0].start_s > 0.5
    assert res1.turns[1].start_frame > res1.turns[0].end_frame
    assert set(res1.transcript_files.keys()) == {"vtt", "srt", "json", "md"}
    for path in res1.transcript_files.values():
        assert path.is_file()
    assert res1.show_notes_path == notes_md
    assert notes_md.is_file()

    vtt_text = res1.transcript_files["vtt"].read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT\n\n")
    assert "<v Alex>Hello everyone and welcome to the show today!" in vtt_text
    assert "[B EY1 S]" not in vtt_text
    assert "[laughter]" not in vtt_text

    json_payload = json_mod.loads(res1.transcript_files["json"].read_text(encoding="utf-8"))
    assert json_payload["version"] == "1.0.0"
    assert len(json_payload["segments"]) == 2
    assert json_payload["segments"][0]["speaker"] == "Alex"
    assert abs(json_payload["segments"][0]["startTime"] - res1.turns[0].start_s) <= 0.002

    md_text = res1.transcript_files["md"].read_text(encoding="utf-8")
    assert "## Welcome" in md_text
    assert "## Deep Dive" in md_text

    notes_text = notes_md.read_text(encoding="utf-8")
    assert "# Transcript Pipeline Episode" in notes_text
    assert "## Cast\n\n- Alex\n- Ben" in notes_text
    assert "Welcome" in notes_text
    assert "Deep Dive" in notes_text

    # Second run from 100% cache produces identical turn timings.
    p2 = FakeTTSProvider()
    res2 = PodcastPipeline(p2).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "episode_cached.wav",
            cache_dir=cache_dir,
            transcript_formats=("vtt",),
        ),
    )
    assert res2.cache_hits == 2
    assert res2.cache_misses == 0
    assert res2.turns == res1.turns


def test_pipeline_invalid_transcript_format_fails_before_synthesis(tmp_path: Path) -> None:
    script = tmp_path / "s.txt"
    script.write_text("Alex: This turn should never be synthesized.\n", encoding="utf-8")
    provider = FakeTTSProvider()
    with pytest.raises(podgen.ConfigurationError, match="Unsupported transcript format"):
        PodcastPipeline(provider).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "out.wav",
                no_cache=True,
                transcript_formats=("vtt", "docx"),
            ),
        )
    assert len(provider.prepare_voice_calls) == 0
    assert len(provider.synthesize_calls) == 0


def test_pipeline_on_error_skip_and_silence_turn_timing_alignment(tmp_path: Path) -> None:
    script = tmp_path / "err.txt"
    script.write_text(
        "Alex: First turn succeeds cleanly.\n"
        "Ben: Second turn fails during synthesis.\n"
        "Alex: Third turn also succeeds cleanly.\n",
        encoding="utf-8",
    )

    # Under on_error='skip': turn 1 omitted; turn 2 keeps turn_index=2.
    dbl_skip = _ConfigurableTestDouble(fail_indices={1})
    res_skip = PodcastPipeline(dbl_skip).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "skip.wav",
            no_cache=True,
            on_error="skip",
            transcript_formats=("json",),
        ),
    )
    assert [t.turn_index for t in res_skip.turns] == [0, 2]
    assert len(res_skip.errors) == 1

    # Under on_error='silence': turn 1 excluded from turns, but 2.0s placeholder shifts turn 2 later.
    dbl_sil = _ConfigurableTestDouble(fail_indices={1})
    res_sil = PodcastPipeline(dbl_sil).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "sil.wav",
            no_cache=True,
            on_error="silence",
            transcript_formats=("json",),
        ),
    )
    assert [t.turn_index for t in res_sil.turns] == [0, 2]
    assert (res_sil.turns[1].start_s - res_skip.turns[1].start_s) >= 2.0


class _ForbidCreateRegistry(ProviderRegistry):
    """ProviderRegistry whose create() raises AssertionError to prove zero provider loads."""

    def create(self, name: str, **kwargs: Any) -> TTSProvider:
        raise AssertionError(f"plan() must never instantiate provider '{name}' (kwargs={kwargs})")


def test_pipeline_plan_zero_provider_load_cache_accuracy_and_anchor_reporting(
    tmp_path: Path,
) -> None:
    script = _make_7_turn_script(tmp_path)
    cache_dir = tmp_path / ".podgen_cache"
    no_create_registry = _ForbidCreateRegistry(load_entry_points=False)

    # Cold cache plan: 0 hits, 7 misses, Turn-1 tier1 anchors reported, 0 provider instantiations.
    plan_cold = PodcastPipeline(registry=no_create_registry).plan(
        script,
        PipelineConfig(
            provider="fake",
            cache_dir=cache_dir,
            transcript_formats=("vtt", "srt"),
        ),
    )
    assert plan_cold.provider == "fake"
    assert plan_cold.output_path is None
    assert plan_cold.sample_rate == 24000
    assert plan_cold.channels == 1
    assert plan_cold.target_lufs == -19.0
    assert plan_cold.cache_hits == 0
    assert plan_cold.cache_misses == 7
    assert plan_cold.chapter_count == 1
    assert plan_cold.transcript_formats == ("vtt", "srt")
    assert plan_cold.estimated_duration_s > 0.0
    assert len(plan_cold.speakers) == 2
    assert len(plan_cold.turns) == 7

    alex_plan, ben_plan = plan_cold.speakers
    assert alex_plan.speaker == "Alex"
    assert alex_plan.mode == "design"
    assert alex_plan.preset == "host_male"
    assert alex_plan.lock_voice is True
    assert alex_plan.prompt_cached is False
    assert alex_plan.anchor_tier == "tier1"
    assert alex_plan.anchor_turn_index == 0

    assert ben_plan.speaker == "Ben"
    assert ben_plan.mode == "design"
    assert ben_plan.preset == "cohost_female"
    assert ben_plan.prompt_cached is False
    assert ben_plan.anchor_tier == "tier1"
    assert ben_plan.anchor_turn_index == 1

    # Also verify zero provider instantiation for omnivoice and openai providers.
    plan_omni = PodcastPipeline(registry=no_create_registry).plan(
        script,
        PipelineConfig(provider="omnivoice", cache_dir=cache_dir),
    )
    assert plan_omni.provider == "omnivoice"
    plan_openai = PodcastPipeline(registry=no_create_registry).plan(
        script,
        PipelineConfig(provider="openai", cache_dir=cache_dir),
    )
    assert plan_openai.provider == "openai"
    assert all(spk.anchor_tier is None for spk in plan_openai.speakers)

    # Populate cache via real run(), then plan() must report 7/7 hits + both prompts cached.
    res = PodcastPipeline().run(
        script,
        PipelineConfig(
            provider="fake",
            output_path=tmp_path / "ep.wav",
            cache_dir=cache_dir,
        ),
    )
    assert res.cache_hits == 0
    assert res.cache_misses == 7

    plan_warm = PodcastPipeline(registry=no_create_registry).plan(
        script,
        PipelineConfig(provider="fake", cache_dir=cache_dir),
        output_path=tmp_path / "ep.wav",
    )
    assert plan_warm.cache_hits == 7
    assert plan_warm.cache_misses == 0
    assert all(spk.prompt_cached for spk in plan_warm.speakers)
    assert all(turn.cached for turn in plan_warm.turns)
    # Cached duration estimate closely tracks actual mixed duration.
    assert abs(plan_warm.estimated_duration_s - res.duration_s) < 0.25

    # Edit turn 7: plan() must predict exact 6 hits + 1 miss matching run().
    edited_script = _make_7_turn_script(
        tmp_path, turn7_text="Brand new seventh turn closing remark."
    )
    plan_partial = PodcastPipeline(registry=no_create_registry).plan(
        edited_script,
        PipelineConfig(provider="fake", cache_dir=cache_dir),
    )
    assert plan_partial.cache_hits == 6
    assert plan_partial.cache_misses == 1
    assert [t.cached for t in plan_partial.turns] == [True, True, True, True, True, True, False]
    assert all(spk.prompt_cached for spk in plan_partial.speakers)


def test_pipeline_plan_probes_asset_headers_and_handles_non_soundfile_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    intro_wav = tmp_path / "intro_48k_stereo.wav"
    t = np.arange(48000, dtype=np.float64) / 48000.0
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    stereo = np.column_stack([tone, tone])
    sf.write(str(intro_wav), stereo, 48000)

    script = tmp_path / "ep_music.md"
    script.write_text(
        f"---\nintro_music: {intro_wav.name}\n---\n"
        "Alex: Planning with a stereo 48kHz intro track.\n",
        encoding="utf-8",
    )

    # Prove load_audio is NEVER called during plan() (only soundfile.info()).
    import podgen.pipeline as pipeline_mod

    def _forbid_load_audio(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("plan() must not decode full waveforms via load_audio()")

    monkeypatch.setattr(pipeline_mod, "load_audio", _forbid_load_audio)

    plan = PodcastPipeline(registry=_ForbidCreateRegistry(load_entry_points=False)).plan(
        script,
        PipelineConfig(provider="fake", no_cache=True),
    )
    assert plan.sample_rate == 48000
    assert plan.channels == 2
    assert plan.target_lufs == -16.0

    # Non-soundfile format (e.g. .mp3 bytes) falls back gracefully without crashing.
    fake_mp3 = tmp_path / "theme.mp3"
    fake_mp3.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00dummy-mp3-payload")
    script_mp3 = tmp_path / "ep_mp3.md"
    script_mp3.write_text(
        f"---\nintro_music: {fake_mp3.name}\n---\n"
        "Alex: Planning with an MP3 intro asset falls back cleanly.\n",
        encoding="utf-8",
    )
    plan_mp3 = PodcastPipeline(registry=_ForbidCreateRegistry(load_entry_points=False)).plan(
        script_mp3,
        PipelineConfig(provider="fake", no_cache=True),
    )
    assert plan_mp3.sample_rate == 44100
    assert plan_mp3.channels == 1
    assert plan_mp3.target_lufs == -19.0


class _DroneRetryTestDouble(_ConfigurableTestDouble):
    """Emits a synthetic 45 Hz drone for the first ``drone_attempts`` calls, then clean speech."""

    def __init__(self, *, drone_attempts: int = 1) -> None:
        super().__init__()
        self._drone_attempts = drone_attempts

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        _ = voice_handle
        idx = self.call_idx
        self.call_idx += 1
        self.synth_requests.append(request)
        sr = 24000
        t = np.arange(sr * 2, dtype=np.float64) / float(sr)
        if idx < self._drone_attempts:
            # 45 Hz sub-65 Hz drone triggers LOW_FREQ_DRONE anomaly.
            samples = (0.25 * np.sin(2.0 * np.pi * 45.0 * t)).astype(np.float32)
        else:
            # Clean speech-band multi-harmonic tone.
            samples = (
                0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 660.0 * t)
            ).astype(np.float32)
        return SynthesizedAudio(samples=samples, sample_rate=sr)


def test_pipeline_anomaly_guard_retries_with_attempt_seed_and_caches_only_clean_take(
    tmp_path: Path,
) -> None:
    from podgen.audio.qc import inspect_turn_audio

    script = tmp_path / "drone.txt"
    turn_text = "Testing pre cache anomaly detection and retry behavior."
    script.write_text(f"Alex: {turn_text}\n", encoding="utf-8")

    cache_dir = tmp_path / ".podgen_cache"
    provider = _DroneRetryTestDouble(drone_attempts=1)
    res = PodcastPipeline(provider).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "recovered.wav",
            cache_dir=cache_dir,
            seed=42,
            qc_retry_attempts=2,
        ),
    )
    assert res.output_path.is_file()
    assert res.qc_report is not None
    assert res.qc_report.passed is True
    assert len(provider.synth_requests) == 2
    assert provider.synth_requests[0].seed == derive_turn_seed(42, "Alex", turn_text, 0, attempt=0)
    assert provider.synth_requests[1].seed == derive_turn_seed(42, "Alex", turn_text, 0, attempt=1)

    # Verify the cached turn WAV is the clean retry (0 anomalies), NOT the attempt-0 drone.
    cached_wavs = list((cache_dir / "turns").glob("*.wav"))
    assert len(cached_wavs) == 1
    cached_buf = load_audio(cached_wavs[0])
    assert inspect_turn_audio(cached_buf, turn_text) == ()

    # Re-run hits 100% cache with 0 synthesis calls.
    provider2 = _DroneRetryTestDouble(drone_attempts=99)
    res2 = PodcastPipeline(provider2).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "recovered_cached.wav",
            cache_dir=cache_dir,
            seed=42,
            qc_retry_attempts=2,
        ),
    )
    assert res2.cache_hits == 1
    assert res2.cache_misses == 0
    assert len(provider2.synth_requests) == 0


def test_pipeline_qc_strict_rejects_unresolved_drone_without_caching(tmp_path: Path) -> None:
    script = tmp_path / "strict_drone.txt"
    script.write_text(
        "Alex: Persistent low frequency drone turn that fails strict check.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".podgen_cache"
    provider = _DroneRetryTestDouble(drone_attempts=99)

    with pytest.raises(TTSSynthesisError, match="LOW_FREQ_DRONE"):
        PodcastPipeline(provider).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "strict_out.wav",
                cache_dir=cache_dir,
                seed=7,
                qc_retry_attempts=1,
                qc_strict=True,
                on_error="fail",
            ),
        )

    assert len(provider.synth_requests) == 2  # attempt 0 + 1 retry
    assert not list((cache_dir / "turns").glob("*.wav"))

    # Under on_error='skip', a second healthy speaker succeeds while the drone turn is rejected uncached.
    two_turn = tmp_path / "strict_two.txt"
    two_turn.write_text(
        "Alex: Persistent low frequency drone turn that fails strict check.\n"
        "Ben: Clean turn from Ben that passes anomaly inspection.\n",
        encoding="utf-8",
    )
    cache_dir2 = tmp_path / ".podgen_cache_skip"
    # First 2 calls (Alex attempt 0 + retry 1) are drones; 3rd call (Ben) is clean.
    provider_skip = _DroneRetryTestDouble(drone_attempts=2)
    res_skip = PodcastPipeline(provider_skip).run(
        two_turn,
        PipelineConfig(
            output_path=tmp_path / "strict_skip.wav",
            cache_dir=cache_dir2,
            seed=7,
            qc_retry_attempts=1,
            qc_strict=True,
            on_error="skip",
        ),
    )
    assert len(res_skip.errors) == 1
    assert res_skip.errors[0].speaker == "Alex"
    assert "LOW_FREQ_DRONE" in res_skip.errors[0].message
    # Only Ben's clean turn was cached.
    assert len(list((cache_dir2 / "turns").glob("*.wav"))) == 1


def test_pipeline_qc_report_json_export_validation_and_strict_broadcast_failure(
    tmp_path: Path,
) -> None:
    import json as json_mod

    # Public API exports check for Spec 4 symbols.
    for attr in (
        "LoudnessMetrics",
        "measure_ebu_r128_metrics",
        "LimiterStats",
        "limit_true_peak_with_stats",
        "master_audio_with_stats",
        "QCProfile",
        "QC_PROFILES",
        "TurnAnomaly",
        "QCCheckResult",
        "AudioQCReport",
        "inspect_turn_audio",
        "evaluate_qc",
    ):
        assert hasattr(podgen, attr)
        assert attr in podgen.__all__

    script = tmp_path / "qc_ep.txt"
    script.write_text(
        "Alex: Welcome back to today's broadcast quality test episode.\n"
        "Ben: Checking EBU R128 loudness metrics and JSON report generation.\n",
        encoding="utf-8",
    )

    # Pre-synthesis validation catches negative qc_retry_attempts and unknown qc_profile.
    p_unused = FakeTTSProvider()
    with pytest.raises(podgen.ConfigurationError, match="qc_retry_attempts"):
        PodcastPipeline(p_unused).run(
            script,
            PipelineConfig(output_path=tmp_path / "x.wav", no_cache=True, qc_retry_attempts=-1),
        )
    with pytest.raises(podgen.ConfigurationError, match="Unknown QC profile"):
        PodcastPipeline(p_unused).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "x.wav", no_cache=True, qc_profile="invalid_profile"
            ),
        )
    assert len(p_unused.prepare_voice_calls) == 0

    # Normal run writes qc_report_path JSON and populates result.qc_report + to_dict().
    qc_json = tmp_path / "reports" / "episode_qc.json"
    res = PodcastPipeline(FakeTTSProvider()).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "qc_ep.wav",
            no_cache=True,
            qc_profile="mono_speech",
            qc_report_path=qc_json,
        ),
    )
    assert res.qc_report is not None
    assert res.qc_report.profile == "mono_speech"
    assert res.qc_report.passed is True
    assert res.qc_report_path == qc_json
    assert qc_json.is_file()

    disk_report = json_mod.loads(qc_json.read_text(encoding="utf-8"))
    assert disk_report["profile"] == "mono_speech"
    assert disk_report["passed"] is True
    assert "integrated_lufs" in disk_report["metrics"]
    assert "Alex" in disk_report["speaker_lufs"]
    assert "Ben" in disk_report["speaker_lufs"]

    res_dict = res.to_dict()
    assert res_dict["qc_report"] == disk_report
    assert res_dict["qc_report_path"] == str(qc_json)

    # Strict broadcast QC failure raises AudioProcessingError when profile target mismatches mix LUFS.
    strict_report = tmp_path / "reports" / "failed_qc.json"
    with pytest.raises(podgen.AudioProcessingError, match="Broadcast QC failed"):
        PodcastPipeline(FakeTTSProvider()).run(
            script,
            PipelineConfig(
                output_path=tmp_path / "strict_fail.wav",
                no_cache=True,
                target_lufs=-19.0,
                qc_profile="ebu_r128",
                qc_report_path=strict_report,
                qc_strict=True,
            ),
        )
    assert strict_report.is_file()
    assert json_mod.loads(strict_report.read_text(encoding="utf-8"))["passed"] is False
    assert not (tmp_path / "strict_fail.wav").exists()


def test_parse_turns_slice_and_resolve_chapter_slice_helpers() -> None:
    from podgen.exceptions import ConfigurationError
    from podgen.models import ChapterItem, PauseItem, ScriptTurn
    from podgen.pipeline import parse_turns_slice, resolve_chapter_slice

    assert parse_turns_slice("1", 5) == {0}
    assert parse_turns_slice("2-4", 5) == {1, 2, 3}
    assert parse_turns_slice("1, 3-4, 5", 5) == {0, 2, 3, 4}

    for bad_spec in ("", "   ", "0", "6", "4-2", "1-6", "1,,2", "1-2-3", "-1", "abc"):
        with pytest.raises(ConfigurationError):
            parse_turns_slice(bad_spec, 5)

    items = (
        ScriptTurn(speaker="Alex", text="Opening teaser line.", line_no=1),
        ChapterItem(title="Intro", line_no=2),
        ScriptTurn(speaker="Alex", text="Welcome to intro.", line_no=3),
        PauseItem(duration_s=0.5, line_no=4),
        ScriptTurn(speaker="Ben", text="Glad to be here.", line_no=5),
        ChapterItem(title="Deep Dive", line_no=6),
        ScriptTurn(speaker="Ben", text="Now for the deep dive.", line_no=7),
        ChapterItem(title="Empty Chapter", line_no=8),
    )

    # Case-insensitive title match and 1-based index match
    assert resolve_chapter_slice("  deep dive ", items) == ({3}, (5, 7))
    assert resolve_chapter_slice("2", items) == ({3}, (5, 7))
    assert resolve_chapter_slice("1", items) == ({1, 2}, (1, 5))
    assert resolve_chapter_slice("0", items) == ({0}, (0, 1))
    assert resolve_chapter_slice("opening", items) == ({0}, (0, 1))

    # Empty chapter and missing chapter errors
    with pytest.raises(ConfigurationError, match="no dialogue turns"):
        resolve_chapter_slice("Empty Chapter", items)
    with pytest.raises(ConfigurationError, match="Available chapters"):
        resolve_chapter_slice("Nonexistent", items)
    with pytest.raises(ConfigurationError, match="no @chapter"):
        resolve_chapter_slice("Intro", (ScriptTurn(speaker="Alex", text="Only turn.", line_no=1),))


def test_slice_preview_turns_and_chapter_preserve_anchors_and_cache_keys(tmp_path: Path) -> None:
    from podgen.exceptions import ConfigurationError

    script = tmp_path / "sliced.txt"
    script.write_text(
        "@chapter Opening Remarks\n"
        "Alex: Welcome everyone to our multi chapter technical podcast episode today.\n"
        "@pause 1.0s\n"
        "Ben: Thanks Alex, excited to cover all three chapters with you today.\n"
        "@chapter Core Architecture\n"
        "Alex: Let us walk through the content addressed cache design step by step.\n"
        "Cara: Jumping in for chapter two only so we can verify speaker filtering.\n"
        "@chapter Wrap Up\n"
        "Ben: That wraps up everything for this week, see you next episode.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".podgen_cache"

    # Mutual exclusion check
    with pytest.raises(ConfigurationError, match="Cannot combine"):
        PodcastPipeline(FakeTTSProvider()).plan(
            script,
            PipelineConfig(turns_slice="1-2", chapter_filter="1", cache_dir=cache_dir),
        )

    # Full-episode dry-run plan establishes ground-truth prompt_keys, anchors, and turn_keys.
    full_plan = PodcastPipeline().plan(
        script,
        PipelineConfig(provider="fake", cache_dir=cache_dir, seed=42),
    )
    assert full_plan.selected_turns == 5
    assert full_plan.total_turns == 5
    assert full_plan.slice_description is None
    full_spk_by_name = {s.speaker: s for s in full_plan.speakers}
    full_turn_by_idx = {t.turn_index: t for t in full_plan.turns}

    # Slice plan for --turns 3-4 (Alex turn 3 + Cara turn 4; Ben is NOT in slice).
    slice_plan = PodcastPipeline().plan(
        script,
        PipelineConfig(provider="fake", cache_dir=cache_dir, seed=42, turns_slice="3-4"),
    )
    assert slice_plan.selected_turns == 2
    assert slice_plan.total_turns == 5
    assert slice_plan.slice_description == "turns 3-4"
    assert [s.speaker for s in slice_plan.speakers] == ["Alex", "Cara"]
    assert [t.turn_index for t in slice_plan.turns] == [2, 3]
    assert slice_plan.cache_hits == 0
    assert slice_plan.cache_misses == 2
    assert slice_plan.estimated_duration_s < full_plan.estimated_duration_s

    # CRITICAL INVARIANT: speaker anchor & prompt_key and turn_key match full render identically!
    for spk_plan in slice_plan.speakers:
        assert spk_plan.prompt_key == full_spk_by_name[spk_plan.speaker].prompt_key
        assert spk_plan.anchor_turn_index == full_spk_by_name[spk_plan.speaker].anchor_turn_index
    for turn_plan in slice_plan.turns:
        assert turn_plan.turn_key == full_turn_by_idx[turn_plan.turn_index].turn_key

    # Execute --turns 3-4 slice: ONLY Alex and Cara voices prepared; ONLY turns 3 & 4 synthesized!
    provider_slice = FakeTTSProvider()
    slice_res = PodcastPipeline(provider_slice).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "slice_3_4.wav",
            cache_dir=cache_dir,
            seed=42,
            turns_slice="3-4",
        ),
    )
    assert [c["speaker"] for c in provider_slice.prepare_voice_calls] == ["Alex", "Cara"]
    assert [t.turn_index for t in slice_res.turns] == [2, 3]
    assert slice_res.cache_hits == 0
    assert slice_res.cache_misses == 2
    # Alex turn 3 is synthesized (turn 1 was anchor, not in slice); Cara turn 4 is her Tier 1 anchor reused!
    assert [r["speaker"] for r in provider_slice.synthesize_calls] == ["Alex"]
    assert (
        len(slice_res.chapters) == 0
    )  # Chapter marker sits BEFORE turn 3 so excluded by --turns 3-4

    # Now execute --chapter "Core Architecture" (which covers turns 3-4 AND includes chapter marker):
    # Both turns 3 & 4 must be 100% CACHE HITS from the --turns 3-4 run!
    provider_ch = FakeTTSProvider()
    ch_res = PodcastPipeline(provider_ch).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "chapter_2.wav",
            cache_dir=cache_dir,
            seed=42,
            chapter_filter="core architecture",
        ),
    )
    assert ch_res.cache_hits == 2
    assert ch_res.cache_misses == 0
    assert len(provider_ch.prepare_voice_calls) == 0
    assert len(provider_ch.synthesize_calls) == 0
    assert [t.turn_index for t in ch_res.turns] == [2, 3]
    assert len(ch_res.chapters) == 1
    assert ch_res.chapters[0].title == "Core Architecture"

    # Full episode run now gets 2 cache hits (turns 3-4) and only synthesizes turns 1, 2, 5!
    provider_full = FakeTTSProvider()
    full_res = PodcastPipeline(provider_full).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "full.wav",
            cache_dir=cache_dir,
            seed=42,
        ),
    )
    assert full_res.cache_hits == 2
    assert full_res.cache_misses == 3
    assert len(full_res.turns) == 5


def test_turn_seed_rerolling_bypasses_anchor_reuse_and_preserves_other_turn_cache(
    tmp_path: Path,
) -> None:
    from podgen.exceptions import ConfigurationError

    script = tmp_path / "reroll.txt"
    script.write_text(
        "Alex: Turn one is Alex's long clean anchor sentence for voice locking.\n"
        "Ben: Turn two is Ben's long clean anchor sentence for voice locking.\n"
        "Alex: Turn three is another full sentence from Alex for re-rolling.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".podgen_cache"

    # Invalid turn_seeds validation
    with pytest.raises(ConfigurationError, match="out of bounds"):
        PodcastPipeline(FakeTTSProvider()).plan(
            script,
            PipelineConfig(cache_dir=cache_dir, turn_seeds={0: 1}),
        )
    with pytest.raises(ConfigurationError, match="out of bounds"):
        PodcastPipeline(FakeTTSProvider()).plan(
            script,
            PipelineConfig(cache_dir=cache_dir, turn_seeds={4: 1}),
        )
    with pytest.raises(ConfigurationError, match="non-negative"):
        PodcastPipeline(FakeTTSProvider()).plan(
            script,
            PipelineConfig(cache_dir=cache_dir, turn_seeds={1: -5}),
        )

    # Initial baseline render with seed=10
    p1 = FakeTTSProvider()
    r1 = PodcastPipeline(p1).run(
        script,
        PipelineConfig(output_path=tmp_path / "base.wav", cache_dir=cache_dir, seed=10),
    )
    assert r1.cache_hits == 0
    assert r1.cache_misses == 3
    # Turn 1 (Alex) & Turn 2 (Ben) reused their Tier 1 anchor audio, so only Turn 3 called synthesize().
    assert len(p1.synthesize_calls) == 1
    assert "Turn three" in p1.synthesize_calls[0]["text"]

    # Re-roll Turn 3 with --turn-seed 3=999: Turns 1 & 2 MUST hit cache, ONLY Turn 3 synthesizes with seed=999!
    p2 = FakeTTSProvider()
    r2 = PodcastPipeline(p2).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "reroll3.wav",
            cache_dir=cache_dir,
            seed=10,
            turn_seeds={3: 999},
        ),
    )
    assert r2.cache_hits == 2
    assert r2.cache_misses == 1
    assert len(p2.synthesize_calls) == 1
    assert p2.synthesize_calls[0]["seed"] == 999
    assert "Turn three" in p2.synthesize_calls[0]["text"]

    # Re-roll Turn 1 (Alex's anchor turn!) with --turn-seed 1=777:
    # MUST bypass anchor_audio reuse and synthesize Turn 1 explicitly with seed=777!
    p3 = FakeTTSProvider()
    r3 = PodcastPipeline(p3).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "reroll1.wav",
            cache_dir=cache_dir,
            seed=10,
            turn_seeds={1: 777},
        ),
    )
    assert r3.cache_hits == 2  # Turns 2 & 3 hit cache!
    assert r3.cache_misses == 1
    assert len(p3.synthesize_calls) == 1
    assert p3.synthesize_calls[0]["seed"] == 777
    assert "Turn one" in p3.synthesize_calls[0]["text"]

    # Inline @seed on Turn 1 also bypasses anchor reuse, and turn_seeds overrides @seed.
    inline_script = tmp_path / "inline_seed.txt"
    inline_script.write_text(
        "@seed 55\n"
        "Alex: Turn one with inline seed fifty five should bypass anchor reuse.\n"
        "@seed reset\n"
        "Alex: Turn two uses derived seed from episode seed.\n",
        encoding="utf-8",
    )
    p4 = FakeTTSProvider()
    PodcastPipeline(p4).run(
        inline_script,
        PipelineConfig(output_path=tmp_path / "inline.wav", no_cache=True, seed=10),
    )
    assert len(p4.synthesize_calls) == 2
    assert p4.synthesize_calls[0]["seed"] == 55

    # Explicit turn_seeds={1: 88} overrides inline @seed 55.
    p5 = FakeTTSProvider()
    PodcastPipeline(p5).run(
        inline_script,
        PipelineConfig(
            output_path=tmp_path / "inline_override.wav",
            no_cache=True,
            seed=10,
            turn_seeds={1: 88},
        ),
    )
    assert p5.synthesize_calls[0]["seed"] == 88


def test_lexicon_integration_transforms_tts_preserves_transcripts_and_surgical_cache(
    tmp_path: Path,
) -> None:
    script = tmp_path / "lex_ep.txt"
    script.write_text(
        "---\n"
        'title: "Cloud Infrastructure"\n'
        "pronunciations:\n"
        '  Kubernetes: "koo-ber-net-eez"\n'
        '  SQL: "sequel"\n'
        "---\n"
        "Alex: Welcome to our intro episode covering general systems architecture today.\n"
        "Ben: We will keep turn two completely free of any lexicon terms at all.\n"
        "Alex: Now let us deploy Kubernetes and query SQL with [laughter] joy.\n",
        encoding="utf-8",
    )
    lex_file = tmp_path / "override.yaml"
    lex_file.write_text('SQL: "ess-cue-ell"\n', encoding="utf-8")
    cache_dir = tmp_path / ".podgen_cache"
    show_notes_path = tmp_path / "notes.md"

    # Run 1: frontmatter + lexicon_path (lexicon_path overrides SQL -> ess-cue-ell)
    p1 = FakeTTSProvider()
    res1 = PodcastPipeline(p1).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "lex1.wav",
            cache_dir=cache_dir,
            seed=42,
            lexicon_path=lex_file,
            transcript_formats=("vtt",),
            show_notes_path=show_notes_path,
        ),
    )
    assert res1.cache_hits == 0
    assert res1.cache_misses == 3
    # Turn 3 was synthesized with transformed text (Kubernetes + ess-cue-ell) and preserved [laughter]
    assert len(p1.synthesize_calls) == 1
    assert "koo-ber-net-eez" in p1.synthesize_calls[0]["text"]
    assert "ess-cue-ell" in p1.synthesize_calls[0]["text"]
    assert "[laughter]" in p1.synthesize_calls[0]["text"]
    assert "Kubernetes" not in p1.synthesize_calls[0]["text"]

    # PipelineResult.turns and exported .vtt transcript preserve original readable spelling!
    assert "Kubernetes" in res1.turns[2].text
    assert "SQL" in res1.turns[2].text
    assert "koo-ber-net-eez" not in res1.turns[2].text

    vtt_text = res1.transcript_files["vtt"].read_text(encoding="utf-8")
    assert "Kubernetes" in vtt_text
    assert "SQL" in vtt_text
    assert "koo-ber-net-eez" not in vtt_text

    # Run 2: Direct Python API pronunciations overrides SQL -> "sequel-pro".
    # ONLY Turn 3 should miss cache; Turns 1 & 2 MUST hit cache!
    p2 = FakeTTSProvider()
    res2 = PodcastPipeline(p2).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "lex2.wav",
            cache_dir=cache_dir,
            seed=42,
            lexicon_path=lex_file,
            pronunciations={"SQL": "sequel-pro"},
        ),
    )
    assert res2.cache_hits == 2
    assert res2.cache_misses == 1
    assert len(p2.synthesize_calls) == 1
    assert "sequel-pro" in p2.synthesize_calls[0]["text"]
    assert "koo-ber-net-eez" in p2.synthesize_calls[0]["text"]


def test_v21_public_reexports_and_version() -> None:
    assert podgen.__version__ == "2.1.0"
    for sym in (
        "apply_lexicon",
        "load_lexicon_file",
        "merge_lexicons",
        "normalize_lexicon",
        "SUPPORTED_SCHEMA_TARGETS",
        "export_schema",
        "generate_schema",
    ):
        assert hasattr(podgen, sym)
        assert sym in podgen.__all__


def test_stateful_custom_auto_provider_preserves_full_script_voice_on_slices(
    tmp_path: Path,
) -> None:
    """Custom third-party provider without select_auto_voice keeps full-script auto voice indices."""
    from podgen.models import SynthesizedAudio, VoiceHandle
    from podgen.tts.base import ProviderCapabilities

    class _StatefulAutoProvider:
        def __init__(self) -> None:
            self._auto_map: dict[str, str] = {}
            self.prepared: list[tuple[str, str]] = []
            self.synthesized: list[tuple[str, str, str]] = []

        @property
        def name(self) -> str:
            return "stateful_custom"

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
                license_spdx="MIT",
                supported_modes=frozenset({"auto", "voice"}),
                supports_voice_profiles=False,
                supports_nonverbal_tags=False,
                supports_phonemes=False,
                supports_concurrent_synthesis=True,
            )

        def list_presets(self) -> dict[str, VoicePreset]:
            return {}

        def prepare_voice(
            self,
            speaker: str,
            profile: VoiceProfile,
            *,
            anchor_text: str | None = None,
            anchor_language: str | None = None,
            anchor_seed: int | None = None,
            cached_prompt_path: Path | None = None,
            cached_anchor_audio: Any = None,
        ) -> VoiceHandle:
            _ = (anchor_text, anchor_language, anchor_seed, cached_prompt_path, cached_anchor_audio)
            if profile.mode == "auto":
                if speaker not in self._auto_map:
                    self._auto_map[speaker] = f"auto_voice_{len(self._auto_map)}"
                voice_name = self._auto_map[speaker]
            else:
                voice_name = profile.voice_id or "default"
            self.prepared.append((speaker, voice_name))
            return VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"custom:{voice_name}",
                mode=profile.mode,
                payload={"voice": voice_name},
            )

        def synthesize(
            self,
            request: SynthesisRequest,
            voice_handle: VoiceHandle | None = None,
        ) -> SynthesizedAudio:
            voice_name = (
                voice_handle.payload["voice"]
                if voice_handle is not None and isinstance(voice_handle.payload, dict)
                else "missing"
            )
            self.synthesized.append((request.speaker, voice_name, request.text))
            t = np.linspace(0.0, 0.5, 12000, endpoint=False, dtype=np.float32)
            samples = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            return SynthesizedAudio(samples=samples, sample_rate=24000)

        def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
            raise NotImplementedError

        def load_voice_handle(self, path: Path, speaker: str, profile: VoiceProfile) -> VoiceHandle:
            raise NotImplementedError

        def close(self) -> None:
            pass

    script = tmp_path / "three_speakers.txt"
    script.write_text(
        "Alex: Turn one spoken by Alex.\n"
        "Ben: Turn two spoken by Ben.\n"
        "Cara: Turn three spoken by Cara.\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".podgen_cache"

    # 1. Ben-only slice primes Alex in full-script order so Ben gets auto_voice_1 (NOT auto_voice_0)
    #    and does NOT unnecessarily prepare Cara.
    p_ben = _StatefulAutoProvider()
    res_ben = PodcastPipeline(p_ben).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "ben.wav",
            cache_dir=cache_dir,
            turns_slice="2",
        ),
    )
    assert res_ben.cache_hits == 0
    assert res_ben.cache_misses == 1
    assert p_ben.prepared == [("Alex", "auto_voice_0"), ("Ben", "auto_voice_1")]
    assert p_ben.synthesized == [("Ben", "auto_voice_1", "Turn two spoken by Ben.")]

    # 2. Subsequent full render hits Ben's cached Turn 2 and synthesizes Alex (auto_voice_0)
    #    and Cara (auto_voice_2) while priming Ben in between so Cara gets auto_voice_2!
    p_full = _StatefulAutoProvider()
    res_full = PodcastPipeline(p_full).run(
        script,
        PipelineConfig(output_path=tmp_path / "full.wav", cache_dir=cache_dir),
    )
    assert res_full.cache_hits == 1
    assert res_full.cache_misses == 2
    assert p_full.prepared == [
        ("Alex", "auto_voice_0"),
        ("Ben", "auto_voice_1"),
        ("Cara", "auto_voice_2"),
    ]
    assert p_full.synthesized == [
        ("Alex", "auto_voice_0", "Turn one spoken by Alex."),
        ("Cara", "auto_voice_2", "Turn three spoken by Cara."),
    ]


def test_qc_guard_uses_lexicon_transformed_text_while_preserving_transcripts(
    tmp_path: Path,
) -> None:
    """inspect_turn_audio() must check duration against lexicon-transformed synth_text."""
    from podgen.models import SynthesizedAudio, VoiceHandle

    class _DurationControlledProvider(FakeTTSProvider):
        def __init__(self, duration_by_substring: dict[str, float]) -> None:
            super().__init__()
            self._duration_by_substring = duration_by_substring
            self.synth_texts: list[str] = []

        def _make_clean_audio(self, duration_s: float) -> SynthesizedAudio:
            n = round(duration_s * self.sample_rate)
            t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
            # 220 Hz + 440 Hz clean speech-band tone (no clipping, no <65 Hz drone, non-silent).
            samples = (
                0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
            ).astype(np.float32)
            return SynthesizedAudio(samples=samples, sample_rate=self.sample_rate)

        def _duration_for(self, text: str) -> float:
            for needle, dur in self._duration_by_substring.items():
                if needle in text:
                    return dur
            return 1.5

        def prepare_voice(
            self,
            speaker: str,
            profile: VoiceProfile,
            *,
            anchor_text: str | None = None,
            anchor_language: str | None = None,
            anchor_seed: int | None = None,
            cached_prompt_path: Path | None = None,
            cached_anchor_audio: Any = None,
        ) -> VoiceHandle:
            handle = super().prepare_voice(
                speaker,
                profile,
                anchor_text=anchor_text,
                anchor_language=anchor_language,
                anchor_seed=anchor_seed,
                cached_prompt_path=cached_prompt_path,
                cached_anchor_audio=cached_anchor_audio,
            )
            if anchor_text is not None and handle.anchor_audio is not None:
                return VoiceHandle(
                    speaker=handle.speaker,
                    provider_name=handle.provider_name,
                    prompt_key=handle.prompt_key,
                    mode=handle.mode,
                    payload=handle.payload,
                    anchor_text=handle.anchor_text,
                    anchor_audio=self._make_clean_audio(self._duration_for(anchor_text)),
                )
            return handle

        def synthesize(
            self,
            request: Any,
            voice_handle: VoiceHandle | None = None,
        ) -> SynthesizedAudio:
            _ = voice_handle
            self.synth_texts.append(request.text)
            return self._make_clean_audio(self._duration_for(request.text))

    # Turn 1 (anchor reuse path): 3 words originally -> max_dur=7.2s, expanded to 14 words -> max_dur=22.6s.
    # 8.5s audio would fail DURATION_TOO_LONG against turn.text, but passes against synth_text!
    # Turn 2 (synthesize path): 3 words originally -> max_dur=7.2s, expanded to 14 words -> 8.5s audio passes!
    # Turn 3 (shortened synthesize path): 12 words originally -> min_dur=0.72s, shortened to 3 words -> min_dur=0.18s.
    # 0.45s audio would fail DURATION_TOO_SHORT against turn.text, but passes against synth_text!
    long_phrase = "one two three four five six seven eight nine ten eleven twelve"
    expansion = "very long multi word spoken pronunciation expansion with twelve extra clear words"
    script = tmp_path / "lex_qc.txt"
    script.write_text(
        f"Alex: Discuss ACRO now.\nAlex: Review ACRO again.\nBen: {long_phrase}\n",
        encoding="utf-8",
    )

    provider = _DurationControlledProvider(
        {
            "Discuss very long": 8.5,
            "Review very long": 8.5,
            "brief ok line": 0.45,
        }
    )
    res = PodcastPipeline(provider).run(
        script,
        PipelineConfig(
            output_path=tmp_path / "lex_qc.wav",
            no_cache=True,
            seed=42,
            qc_retry_attempts=2,
            qc_strict=True,
            qc_profile="mono_speech",
            transcript_formats=("vtt",),
            pronunciations={
                "ACRO": expansion,
                long_phrase: "brief ok line",
            },
        ),
    )

    # Turn 1 reused its anchor without falling back to synthesize(); Turn 2 & Turn 3 synthesized once (0 retries).
    assert provider.synth_texts == [
        f"Review {expansion} again.",
        "brief ok line",
    ]
    # Transcripts & PipelineResult.turns preserve original readable spelling.
    assert [t.text for t in res.turns] == [
        "Discuss ACRO now.",
        "Review ACRO again.",
        long_phrase,
    ]
    vtt_text = res.transcript_files["vtt"].read_text(encoding="utf-8")
    assert "Discuss ACRO now." in vtt_text
    assert "Review ACRO again." in vtt_text
    assert long_phrase in vtt_text
    assert expansion not in vtt_text
    assert "brief ok line" not in vtt_text
