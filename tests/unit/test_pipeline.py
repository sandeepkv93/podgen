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
