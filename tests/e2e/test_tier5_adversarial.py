"""Tier 5: Opaque-box adversarial hardening & regression E2E tests."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.e2e.conftest import (
    independent_lufs,
    independent_true_peak_dbtp,
    measure_rms_db,
    probe_ffprobe,
    read_audio_file,
    write_empty_wav,
    write_music_bed_wav,
    write_ref_voice_wav,
    write_script,
    write_sfx_wav,
)


def _make_fake_omnivoice_model(
    *,
    f0_hz: float = 155.0,
    record_calls: list[dict[str, Any]] | None = None,
    record_prompts: list[dict[str, Any]] | None = None,
    json_prompts: bool = True,
) -> tuple[Any, Any]:
    """Build a pure-Python test double conforming to OmniVoiceModelProtocol and a prompt loader."""

    class _FakePrompt:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save(self, path: Path | str) -> None:
            if json_prompts:
                Path(path).write_text(
                    json.dumps({"fake_omnivoice_prompt": self.tag}), encoding="utf-8"
                )
            else:
                Path(path).write_bytes(b"OMNIVOICE_BIN:" + self.tag.encode("utf-8"))

        @classmethod
        def load(cls, path: Path | str) -> _FakePrompt:
            raw = Path(path).read_bytes()
            if raw.lstrip().startswith(b"{"):
                data = json.loads(raw.decode("utf-8"))
                return cls(str(data.get("fake_omnivoice_prompt", "loaded")))
            return cls(raw.decode("utf-8", errors="replace"))

    class _FakeOmniVoiceModel:
        sampling_rate = 24000
        device = "cpu"

        def supported_language_ids(self) -> set[str]:
            return {"en", "es", "zh", "fr", "de", "ja"}

        def supported_language_names(self) -> set[str]:
            return {"english", "spanish", "chinese", "french", "german", "japanese"}

        def create_voice_clone_prompt(
            self,
            ref_audio: Any,
            ref_text: str | None = None,
            preprocess_prompt: bool = True,
        ) -> _FakePrompt:
            if record_prompts is not None:
                record_prompts.append(
                    {
                        "ref_audio": ref_audio,
                        "ref_text": ref_text,
                        "preprocess_prompt": preprocess_prompt,
                    }
                )
            return _FakePrompt(str(ref_text or "cloned"))

        def generate(self, text: str | list[str], **kwargs: Any) -> list[np.ndarray]:
            if record_calls is not None:
                record_calls.append({"text": text, **kwargs})
            text_str = text[0] if isinstance(text, list) else str(text)
            speed = float(kwargs.get("speed") or 1.0)
            dur_s = max(0.55, min(6.0, (max(1, len(text_str.split())) * 0.25) / max(speed, 0.25)))
            n = round(dur_s * self.sampling_rate)
            t = np.arange(n, dtype=np.float64) / float(self.sampling_rate)
            sig = 0.20 * np.sin(2.0 * np.pi * f0_hz * t)
            return [sig.astype(np.float32)]

    return _FakeOmniVoiceModel(), _FakePrompt.load


def _count_non_bracket_words(text: str) -> int:
    cleaned = re.sub(r"\[[^\]]*\]", " ", text)
    return len([tok for tok in cleaned.split() if tok.strip()])


# ---------------------------------------------------------------------------
# 1. Closed-Vocab Rejections (validate, frontmatter, voice-create, DI pre-load)
# ---------------------------------------------------------------------------


def test_t5_closed_vocab_invalid_tokens_validate_frontmatter_voice_create_and_di(
    run_podgen, tmp_path: Path
) -> None:
    import podgen

    bad_tokens = [
        "warm",
        "calm",
        "adult",
        "male, female",
        "male, 男",
        "british accent, 四川话",
    ]
    plain_script = write_script(tmp_path, "plain.txt", "Alex: Closed vocabulary check.\n")

    for idx, bad in enumerate(bad_tokens):
        res_val = run_podgen(["validate", str(plain_script), "--voice", f"Alex=design:{bad}"])
        assert res_val.returncode == 1, f"validate --voice should fail for {bad!r}"

        fm_script = write_script(
            tmp_path,
            f"fm_bad_{idx}.md",
            (
                "---\n"
                "voices:\n"
                "  Alex:\n"
                "    mode: design\n"
                f"    instruct: {json.dumps(bad, ensure_ascii=False)}\n"
                "---\n"
                "Alex: Frontmatter closed vocab check.\n"
            ),
        )
        res_fm = run_podgen(["validate", str(fm_script)])
        assert res_fm.returncode == 1, f"validate frontmatter should fail for {bad!r}"

        pt_out = tmp_path / f"bad_{idx}.pt"
        res_vc = run_podgen(
            ["voice-create", "--provider", "fake", "--design", bad, "-o", str(pt_out)]
        )
        assert res_vc.returncode == 1, f"voice-create should fail for {bad!r}"
        assert not pt_out.exists()

    # DI pre-load guarantee: model_loader is NEVER invoked on invalid closed-vocab tokens
    loader_called = False

    def fail_loader(**_: Any) -> Any:
        nonlocal loader_called
        loader_called = True
        raise AssertionError("model_loader must not be called for invalid closed-vocab tokens")

    for bad in ("warm", "male, 男", "british accent, 四川话"):
        provider = podgen.OmniVoiceProvider(model_loader=fail_loader)
        with pytest.raises(podgen.VoiceValidationError):
            podgen.PodcastPipeline(
                config=podgen.PipelineConfig(
                    output_path=tmp_path / "never.wav",
                    no_cache=True,
                    voices={"Alex": podgen.VoiceProfile(mode="design", instruct=bad)},
                ),
                provider=provider,
            ).run(plain_script)
    assert loader_called is False


# ---------------------------------------------------------------------------
# 2 & 3. --on-error silence anchor exclusion, prepare_voice partial failure, all-fail
# ---------------------------------------------------------------------------


def test_t5_on_error_silence_anchor_exclusion_partial_prepare_failure_and_all_fail(
    run_podgen, tmp_path: Path
) -> None:
    import podgen

    ref = write_ref_voice_wav(tmp_path / "sp.wav", duration_s=1.2, f0_hz=155.0)
    sp = read_audio_file(ref).samples[:, 0].copy()

    anchor_texts: list[str | None] = []

    class _SelectiveFailProvider:
        name = "sel_fail"
        supports_native_speed = True
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(
            self,
            speaker: str,
            profile: Any,
            *,
            anchor_text: str | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = kwargs
            anchor_texts.append(anchor_text)
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"k:{speaker}",
                mode=profile.mode,
                payload={"speaker": speaker},
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            _ = voice_handle
            if "FAIL_ANCHOR" in request.text:
                raise podgen.TTSSynthesisError("Turn 0 failed")
            return podgen.SynthesizedAudio(samples=sp.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(handle.speaker, encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "anchor_fail.txt",
        (
            "Alex: FAIL_ANCHOR twelve clean words that qualify as a Tier one anchor.\n"
            "Alex: Second turn succeeds cleanly with normal speech.\n"
            "Ben: Third turn succeeds cleanly.\n"
        ),
    )
    cache_dir = tmp_path / ".podgen_cache"
    out_wav = tmp_path / "out_silence.wav"
    res = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out_wav,
            on_error="silence",
            cache_dir=cache_dir,
            pause_scale=0.0,
        ),
        provider=_SelectiveFailProvider(),
    ).run(script)

    assert out_wav.is_file()
    assert len(anchor_texts) == 2
    assert len(res.errors) == 1
    assert res.errors[0].turn_index == 0
    # Silence placeholder MUST NOT be cached (only 2 successful turn WAVs cached)
    assert len(list((cache_dir / "turns").glob("*.wav"))) == 2
    info = read_audio_file(out_wav)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8
    assert measure_rms_db(info.samples, info.sample_rate, start_s=0.0, end_s=1.9) < -60.0

    # Partial prepare_voice() RuntimeError under on_error="silence"
    class _PrepareFailBenProvider(_SelectiveFailProvider):
        def prepare_voice(
            self,
            speaker: str,
            profile: Any,
            *,
            anchor_text: str | None = None,
            **kwargs: Any,
        ) -> Any:
            if speaker == "Ben":
                raise RuntimeError("Ben voice prep failed")
            return super().prepare_voice(speaker, profile, anchor_text=anchor_text, **kwargs)

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            if request.speaker == "Ben":
                raise podgen.TTSSynthesisError("Ben synthesis failed after prep failure")
            return super().synthesize(request, voice_handle)

    s_partial = write_script(
        tmp_path,
        "partial_prep.txt",
        "Alex: Alex speaks clearly.\nBen: Ben fails prep and synth.\n",
    )
    out_partial = tmp_path / "partial_prep.wav"
    res_partial = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out_partial, on_error="silence", no_cache=True),
        provider=_PrepareFailBenProvider(),
    ).run(s_partial)
    assert out_partial.is_file()
    assert len(res_partial.errors) == 1
    assert res_partial.errors[0].speaker == "Ben"

    # All-turns-fail under on_error="silence" and "skip" fails cleanly without creating output
    class _AllFailProvider(_SelectiveFailProvider):
        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            _ = (request, voice_handle)
            raise podgen.TTSSynthesisError("All turns fail")

    for pol in ("silence", "skip"):
        all_fail_out = tmp_path / f"all_fail_{pol}.wav"
        with pytest.raises(podgen.TTSSynthesisError, match="All 2 dialogue turns failed"):
            podgen.PodcastPipeline(
                config=podgen.PipelineConfig(output_path=all_fail_out, on_error=pol, no_cache=True),
                provider=_AllFailProvider(),
            ).run(s_partial)
        assert not all_fail_out.exists()

    # CLI exit 1 on runtime failure (empty/0-turn script & silent ref_audio)
    silent_ref = write_music_bed_wav(
        tmp_path / "silent_ref.wav", duration_s=1.0, sample_rate=24000, channels=1, amplitude=0.0
    )
    bad_cli = run_podgen(
        [
            "generate",
            str(s_partial),
            "--provider",
            "fake",
            "--voice",
            f"Alex=clone:{silent_ref}",
            "-o",
            str(tmp_path / "never_cli.wav"),
        ]
    )
    assert bad_cli.returncode == 1
    assert not (tmp_path / "never_cli.wav").exists()


# ---------------------------------------------------------------------------
# 4. <400ms, pure-silence TTS, and sub-100ms non-native speed=4.0 (Bug D)
# ---------------------------------------------------------------------------


def test_t5_all_silent_tts_and_sub400ms_mixed_dsp_safety(tmp_path: Path) -> None:
    import podgen

    class _ZeroTTSProvider:
        name = "zero_tts"
        supports_native_speed = True
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            _ = kwargs
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="z",
                mode=profile.mode,
                payload="z",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            _ = (request, voice_handle)
            return podgen.SynthesizedAudio(
                samples=np.zeros(12000, dtype=np.float32), sample_rate=24000
            )

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("z", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "sil_tts.txt", "Alex: Silent output test.\n")
    out_sil = tmp_path / "all_silent.wav"
    res_sil = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out_sil, no_cache=True),
        provider=_ZeroTTSProvider(),
    ).run(script)
    assert out_sil.is_file()
    assert not math.isfinite(res_sil.integrated_lufs)
    sil_info = read_audio_file(out_sil)
    assert np.all(np.isfinite(sil_info.samples))
    assert float(np.max(np.abs(sil_info.samples))) == 0.0

    # Pure-silence TTS combined with <400ms music and <400ms @sfx
    short_bg = write_music_bed_wav(tmp_path / "bg_300ms.wav", duration_s=0.3, channels=2)
    short_sfx = write_sfx_wav(tmp_path / "sfx_200ms.wav", duration_s=0.2, channels=2)
    s_sil_music = write_script(
        tmp_path,
        "sil_music.txt",
        f"Alex: Silent speech.\n@sfx {short_sfx} mode=overlay\n",
    )
    out_sil_music = tmp_path / "sil_music.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out_sil_music, background_music=short_bg, no_cache=True
        ),
        provider=_ZeroTTSProvider(),
    ).run(s_sil_music)
    sm_info = read_audio_file(out_sil_music)
    assert np.all(np.isfinite(sm_info.samples))
    assert independent_true_peak_dbtp(sm_info.samples) <= -1.0

    # Sub-400ms (0.18s) stereo speech-only mastering
    t = np.arange(4320, dtype=np.float64) / 24000.0
    short_speech = (0.20 * np.sin(2.0 * np.pi * 190.0 * t)).astype(np.float32)

    class _ShortProvider(_ZeroTTSProvider):
        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            _ = (request, voice_handle)
            return podgen.SynthesizedAudio(samples=short_speech.copy(), sample_rate=24000)

    out_sub = tmp_path / "sub400_stereo.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out_sub, channels="stereo", target_lufs=-16.0, no_cache=True
        ),
        provider=_ShortProvider(),
    ).run(script)
    sub_info = read_audio_file(out_sub)
    assert sub_info.channels == 2
    assert np.all(np.isfinite(sub_info.samples))
    assert abs(independent_lufs(sub_info.samples, sub_info.sample_rate) - (-16.0)) <= 1.0
    assert independent_true_peak_dbtp(sub_info.samples) <= -1.0

    # Sub-400ms speech + 0.25s intro/bg/outro + 0.15s @sfx overlay + pause_scale=0.0
    short_intro = write_music_bed_wav(tmp_path / "intro_250ms.wav", duration_s=0.25, channels=2)
    short_outro = write_music_bed_wav(tmp_path / "outro_250ms.wav", duration_s=0.25, channels=2)
    sfx_150 = write_sfx_wav(tmp_path / "sfx_150ms.wav", duration_s=0.15, channels=2)
    s_combo = write_script(
        tmp_path,
        "sub_combo.txt",
        f"Alex: Quick.\n@sfx {sfx_150} mode=overlay\n",
    )
    out_combo = tmp_path / "sub_combo.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out_combo,
            intro_music=short_intro,
            background_music=short_bg,
            outro_music=short_outro,
            pause_scale=0.0,
            no_cache=True,
        ),
        provider=_ShortProvider(),
    ).run(s_combo)
    combo_info = read_audio_file(out_combo)
    assert np.all(np.isfinite(combo_info.samples))
    assert abs(independent_lufs(combo_info.samples, combo_info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(combo_info.samples) <= -1.0


@pytest.mark.ffmpeg
def test_t5_short_nonnative_speed_4_ffmpeg_fallback_no_crash(tmp_path: Path) -> None:
    import podgen

    t = np.arange(720, dtype=np.float64) / 24000.0  # 30 ms @ 24 kHz
    tiny_wave = (0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)

    class _ShortNonNativeProvider:
        name = "short_nonnative"
        supports_native_speed = False
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            _ = kwargs
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="sn",
                mode=profile.mode,
                payload="sn",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            _ = (request, voice_handle)
            return podgen.SynthesizedAudio(samples=tiny_wave.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("sn", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(tmp_path, "short_fast.txt", "Alex: Hi.\n")
    out = tmp_path / "short_fast.wav"
    res = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out,
            speed=4.0,
            cache_dir=tmp_path / ".podgen_cache",
        ),
        provider=_ShortNonNativeProvider(),
    ).run(script)
    assert out.is_file()
    assert res.duration_s > 0.0
    info = read_audio_file(out)
    assert info.num_frames > 0
    assert np.all(np.isfinite(info.samples))


# ---------------------------------------------------------------------------
# 5. <2s & 0-ms music assets (mixed & with --chapter-split)
# ---------------------------------------------------------------------------


def test_t5_short_and_zero_ms_music_with_short_speech_and_chapter_split(
    run_podgen, tmp_path: Path
) -> None:
    intro = write_music_bed_wav(tmp_path / "intro_350.wav", duration_s=0.35, channels=2)
    bg = write_music_bed_wav(tmp_path / "bg_450.wav", duration_s=0.45, channels=2)
    outro = write_music_bed_wav(tmp_path / "outro_300.wav", duration_s=0.30, channels=2)
    script = write_script(
        tmp_path,
        "short_split.txt",
        "Alex: Hi.\n@chapter Two\nBen: Bye.\n",
    )

    out_short = tmp_path / "short_split.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--intro-music",
            str(intro),
            "--background-music",
            str(bg),
            "--outro-music",
            str(outro),
            "--chapter-split",
            "--no-cache",
            "-o",
            str(out_short),
        ]
    ).assert_ok()

    info = read_audio_file(out_short)
    assert np.all(np.isfinite(info.samples))
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0
    splits = sorted(tmp_path.glob("short_split_*.wav"))
    assert [p.name for p in splits] == ["short_split_00_opening.wav", "short_split_01_two.wav"]
    assert abs(sum(read_audio_file(p).duration_s for p in splits) - info.duration_s) <= 0.15

    # All 0-ms empty WAVs -> falls back to 24 kHz mono speech-only with valid splits
    e_intro = write_empty_wav(tmp_path / "e_intro.wav")
    e_bg = write_empty_wav(tmp_path / "e_bg.wav")
    e_outro = write_empty_wav(tmp_path / "e_outro.wav")
    out_empty = tmp_path / "empty_music.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--intro-music",
            str(e_intro),
            "--background-music",
            str(e_bg),
            "--outro-music",
            str(e_outro),
            "--chapter-split",
            "--no-cache",
            "-o",
            str(out_empty),
        ]
    ).assert_ok()
    e_info = read_audio_file(out_empty)
    assert e_info.sample_rate == 24000
    assert e_info.channels == 1
    assert np.all(np.isfinite(e_info.samples))

    # Mixed 0-ms intro/outro + 20ms bg music on 1-turn script with pause_scale=0.0
    bg_20ms = write_music_bed_wav(tmp_path / "bg_20ms.wav", duration_s=0.02, channels=2)
    s_one = write_script(tmp_path, "one_turn.txt", "Alex: Ultra short music test.\n")
    out_mix0 = tmp_path / "mix20ms.wav"
    run_podgen(
        [
            "generate",
            str(s_one),
            "--provider",
            "fake",
            "--intro-music",
            str(e_intro),
            "--background-music",
            str(bg_20ms),
            "--outro-music",
            str(e_outro),
            "--pause-scale",
            "0.0",
            "--no-cache",
            "-o",
            str(out_mix0),
        ]
    ).assert_ok()
    m_info = read_audio_file(out_mix0)
    assert np.all(np.isfinite(m_info.samples))
    assert independent_true_peak_dbtp(m_info.samples) <= -1.0
    assert abs(independent_lufs(m_info.samples, m_info.sample_rate) - (-16.0)) <= 0.8


# ---------------------------------------------------------------------------
# 6. Duplicate/emoji/long --chapter-split & empty-chapter .flac / .mp3 (Bug C)
# ---------------------------------------------------------------------------


def test_t5_chapter_split_pure_emoji_long_title_duplicates_and_empty_flac(
    run_podgen, tmp_path: Path
) -> None:
    import podgen

    long_title = "Very Long Chapter Title With Many Words Extending Beyond Forty Eight Chars"
    script = write_script(
        tmp_path,
        "chapters_adv.txt",
        (
            "Alex: Pre-chapter opening remarks.\n"
            "@chapter Deep Dive\n"
            "Ben: First deep dive.\n"
            "@chapter Deep Dive\n"
            "Alex: Second deep dive.\n"
            "@chapter 🎉🔥\n"
            "Ben: Emoji chapter.\n"
            f"@chapter {long_title}\n"
            "Alex: Final long chapter.\n"
        ),
    )
    out_wav = tmp_path / "ep.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--chapter-split",
            "--no-cache",
            "-o",
            str(out_wav),
        ]
    ).assert_ok()

    split_files = sorted(tmp_path.glob("ep_*.wav"))
    assert len(split_files) == 5
    names = [p.name for p in split_files]
    assert names[0] == "ep_00_opening.wav"
    assert names[1] == "ep_01_deep-dive.wav"
    assert names[2] == "ep_02_deep-dive.wav"
    assert names[3] == "ep_03_chapter.wav"
    assert names[4].startswith("ep_04_")
    assert len(names[4].removeprefix("ep_04_").removesuffix(".wav")) <= 48

    main_info = read_audio_file(out_wav)
    split_sum = sum(read_audio_file(p).duration_s for p in split_files)
    assert abs(split_sum - main_info.duration_s) <= 0.15

    # Consecutive + trailing empty @chapter markers exported to .flac (Bug C regression)
    s_empty_ch = write_script(
        tmp_path,
        "empty_ch.txt",
        "@chapter EmptyOne\n@chapter Main\nAlex: Spoken content here.\n@chapter TrailingEmpty\n",
    )
    out_flac = tmp_path / "empty_ch.flac"
    run_podgen(
        [
            "generate",
            str(s_empty_ch),
            "--provider",
            "fake",
            "--chapter-split",
            "--no-cache",
            "-o",
            str(out_flac),
        ]
    ).assert_ok()
    flac_splits = sorted(tmp_path.glob("empty_ch_*.flac"))
    assert len(flac_splits) == 3
    for p in flac_splits:
        assert p.stat().st_size > 0
        info = read_audio_file(p)
        assert info.num_frames > 0
    assert (
        abs(
            sum(read_audio_file(p).duration_s for p in flac_splits)
            - read_audio_file(out_flac).duration_s
        )
        <= 0.15
    )

    # Partial on_error="skip" emptying a chapter with --chapter-split to .flac
    ref = write_ref_voice_wav(tmp_path / "sp.wav", duration_s=1.0, f0_hz=155.0)
    sp = read_audio_file(ref).samples[:, 0].copy()

    class _FailFirstTurnProvider:
        name = "fail_first"
        supports_native_speed = True
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            _ = kwargs
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="ff",
                mode=profile.mode,
                payload="ff",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            _ = voice_handle
            if "FAIL" in request.text:
                raise podgen.TTSSynthesisError("Skipped turn")
            return podgen.SynthesizedAudio(samples=sp.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("ff", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    s_skip_ch = write_script(
        tmp_path,
        "skip_ch.txt",
        "@chapter EmptyBySkip\nAlex: FAIL this turn.\n@chapter Real\nBen: Valid speech.\n",
    )
    out_skip_flac = tmp_path / "skip_ch.flac"
    res_skip = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out_skip_flac,
            on_error="skip",
            chapter_split=True,
            no_cache=True,
        ),
        provider=_FailFirstTurnProvider(),
    ).run(s_skip_ch)
    assert len(res_skip.chapter_files) == 2
    for ch_path in res_skip.chapter_files:
        assert ch_path.stat().st_size > 0
        assert read_audio_file(ch_path).num_frames > 0


@pytest.mark.ffmpeg
def test_t5_chapter_split_empty_and_emoji_mp3_ffmpeg(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "mp3_ch.txt",
        (
            "@chapter EmptyStart\n"
            "@chapter 🎉🔥\n"
            "Alex: First real MP3 chapter.\n"
            "@chapter TrailingEmpty\n"
        ),
    )
    out_mp3 = tmp_path / "mp3_ep.mp3"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--chapter-split",
            "--no-cache",
            "-o",
            str(out_mp3),
        ]
    ).assert_ok()
    mp3_splits = sorted(tmp_path.glob("mp3_ep_*.mp3"))
    assert len(mp3_splits) == 3
    for p in mp3_splits:
        assert p.stat().st_size > 0
        info = read_audio_file(p)
        assert info.num_frames > 0


# ---------------------------------------------------------------------------
# 7. Corrupt .podgen_cache/ half-pairs, bad schema_version, 0-byte & .tmp_* hygiene
# ---------------------------------------------------------------------------


def test_t5_corrupt_cache_half_pairs_bad_prompt_json_and_tmp_hygiene(
    run_podgen, tmp_path: Path
) -> None:
    script = write_script(
        tmp_path,
        "cache_corrupt.txt",
        (
            "Alex: First turn establishes Alex's anchor voice profile cleanly.\n"
            "Ben: Second turn establishes Ben's anchor voice profile cleanly.\n"
            "Alex: Third turn tests partial cache corruption recovery.\n"
        ),
    )
    cache_dir = tmp_path / ".podgen_cache"
    out1 = tmp_path / "c1.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out1),
        ]
    ).assert_ok()

    turn_wavs = sorted((cache_dir / "turns").glob("*.wav"))
    prompt_pts = sorted((cache_dir / "prompts").glob("*.pt"))
    assert len(turn_wavs) == 3
    assert len(prompt_pts) == 2

    # 1) Orphan .json (delete .wav)
    turn_wavs[0].unlink()
    # 2) Orphan .wav (delete .json)
    turn_wavs[1].with_suffix(".json").unlink()
    # 3) 0-byte .wav
    turn_wavs[2].write_bytes(b"")
    # 4) Bad schema_version in prompt .json sidecar
    prompt_pts[0].with_suffix(".json").write_text(
        json.dumps({"schema_version": 999, "provider": "fake"}), encoding="utf-8"
    )
    # 5) 0-byte .pt
    prompt_pts[1].write_bytes(b"")

    out2 = tmp_path / "c2.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(out2),
        ]
    ).assert_ok()

    assert len(list((cache_dir / "turns").glob("*.wav"))) == 3
    assert len(list((cache_dir / "prompts").glob("*.pt"))) == 2
    assert not list((cache_dir / "turns").glob(".tmp_*"))
    assert not list((cache_dir / "prompts").glob(".tmp_*"))

    info = read_audio_file(out2)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


# ---------------------------------------------------------------------------
# 8. OmniVoice DI Turn-7 edit & .pt deletion recovery (Bug B)
# ---------------------------------------------------------------------------


def test_t5_omnivoice_di_turn7_pt_deletion_and_turn7_edit_recovery(tmp_path: Path) -> None:
    import podgen

    def _write_8_turn(turn7_text: str) -> Path:
        return write_script(
            tmp_path,
            "ep8.txt",
            (
                "Alex: Welcome back everyone to today's episode about reliable caching and audio pipelines.\n"
                "Ben: Glad to join you today for this walkthrough of multi-speaker voice locking.\n"
                "Alex: Turn three continues the overview.\n"
                "Ben: Turn four expands on storage.\n"
                "Alex: Turn five checks deterministic seeds.\n"
                "Ben: Turn six verifies speed stability.\n"
                f"Alex: {turn7_text}\n"
                "Ben: Turn eight wraps up cleanly.\n"
            ),
        )

    cache_dir = tmp_path / ".podgen_cache"

    # Run 1
    calls1: list[dict[str, Any]] = []
    prompts1: list[dict[str, Any]] = []
    model1, loader = _make_fake_omnivoice_model(
        record_calls=calls1, record_prompts=prompts1, json_prompts=True
    )
    res1 = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=tmp_path / "r1.wav", cache_dir=cache_dir, seed=7),
        provider=podgen.OmniVoiceProvider(model=model1, prompt_loader=loader),
    ).run(_write_8_turn("Seventh turn initial text."))
    assert len(prompts1) == 2
    assert len(calls1) == 8
    assert res1.cache_hits == 0
    assert res1.cache_misses == 8

    # Run 2: Turn 7 edited, JSON .pt prompts intact -> 0 prompt recreations, 1 generate call!
    calls2: list[dict[str, Any]] = []
    prompts2: list[dict[str, Any]] = []
    model2, _ = _make_fake_omnivoice_model(
        record_calls=calls2, record_prompts=prompts2, json_prompts=True
    )
    res2 = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=tmp_path / "r2.wav", cache_dir=cache_dir, seed=7),
        provider=podgen.OmniVoiceProvider(model=model2, prompt_loader=loader),
    ).run(_write_8_turn("Seventh turn edited once."))
    assert len(prompts2) == 0
    assert len(calls2) == 1
    assert res2.cache_hits == 7
    assert res2.cache_misses == 1

    # Run 3: Delete prompts/*.pt while keeping turns/*.wav + edit Turn 7 again
    for pt in (cache_dir / "prompts").glob("*.pt"):
        pt.unlink()
    calls3: list[dict[str, Any]] = []
    prompts3: list[dict[str, Any]] = []
    model3, _ = _make_fake_omnivoice_model(
        record_calls=calls3, record_prompts=prompts3, json_prompts=True
    )
    res3 = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=tmp_path / "r3.wav", cache_dir=cache_dir, seed=7),
        provider=podgen.OmniVoiceProvider(model=model3, prompt_loader=loader),
    ).run(_write_8_turn("Seventh turn edited after pt deletion."))
    # Only Alex needs prepare_voice (Ben has 0 turn misses!)
    assert len(prompts3) == 1
    # Re-encoded from cached Turn-1 WAV with 4800-sample trailing silence!
    ref_samples, ref_sr = prompts3[0]["ref_audio"]
    assert ref_sr == 24000
    assert np.all(ref_samples[-4800:] == 0.0)
    assert len(calls3) == 1
    assert res3.cache_hits == 7
    assert res3.cache_misses == 1
    assert list((cache_dir / "prompts").glob("*.pt"))


# ---------------------------------------------------------------------------
# 9. OmniVoice DI ref_audio edge cases & same-size byte edit invalidation
# ---------------------------------------------------------------------------


def test_t5_omnivoice_di_ref_audio_edge_cases_and_same_size_byte_edit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import podgen

    # (a) 22s ref_audio warns >20s and succeeds with 22*24000 + 4800 samples
    ref_22 = write_ref_voice_wav(tmp_path / "ref22.wav", duration_s=22.0, f0_hz=150.0)
    prompts_22: list[dict[str, Any]] = []
    model_22, _ = _make_fake_omnivoice_model(record_prompts=prompts_22)
    with caplog.at_level(logging.WARNING):
        podgen.OmniVoiceProvider(model=model_22).prepare_voice(
            "Alex", podgen.VoiceProfile(mode="clone", ref_audio=ref_22)
        )
    assert ">20s" in caplog.text
    arr_22, sr_22 = prompts_22[0]["ref_audio"]
    assert sr_22 == 24000
    assert len(arr_22) == 22 * 24000 + 4800
    assert np.all(arr_22[-4800:] == 0.0)

    # (b) 31s ref_audio WITHOUT ref_text succeeds with >20s warning
    caplog.clear()
    ref_31 = write_ref_voice_wav(tmp_path / "ref31.wav", duration_s=31.0, f0_hz=150.0)
    prompts_31: list[dict[str, Any]] = []
    model_31, _ = _make_fake_omnivoice_model(record_prompts=prompts_31)
    with caplog.at_level(logging.WARNING):
        podgen.OmniVoiceProvider(model=model_31).prepare_voice(
            "Alex", podgen.VoiceProfile(mode="clone", ref_audio=ref_31)
        )
    assert ">20s" in caplog.text
    assert len(prompts_31) == 1

    # (c) 31s ref_audio WITH ref_text raises VoiceValidationError
    with pytest.raises(podgen.VoiceValidationError, match=r"30\.0s"):
        podgen.OmniVoiceProvider(model=model_31).prepare_voice(
            "Alex",
            podgen.VoiceProfile(mode="clone", ref_audio=ref_31, ref_text="Transcript provided."),
        )

    # (d) Same-size, same-duration ref_audio byte edit busts cache in OmniVoice DI
    ref_same = write_ref_voice_wav(tmp_path / "same_size.wav", duration_s=2.0, f0_hz=130.0)
    orig_size = ref_same.stat().st_size
    script = write_script(tmp_path, "clone_ep.txt", "Alex: Cloned voice line.\n")
    cache_dir = tmp_path / ".podgen_cache"
    cfg = podgen.PipelineConfig(
        output_path=tmp_path / "cl1.wav",
        cache_dir=cache_dir,
        voices={
            "Alex": podgen.VoiceProfile(mode="clone", ref_audio=ref_same, ref_text="Sample ref.")
        },
    )
    calls_a: list[dict[str, Any]] = []
    prompts_a: list[dict[str, Any]] = []
    model_a, loader = _make_fake_omnivoice_model(record_calls=calls_a, record_prompts=prompts_a)
    r_a = podgen.PodcastPipeline(
        config=cfg, provider=podgen.OmniVoiceProvider(model=model_a, prompt_loader=loader)
    ).run(script)
    assert r_a.cache_misses == 1
    assert len(prompts_a) == 1

    write_ref_voice_wav(ref_same, duration_s=2.0, f0_hz=220.0)
    assert ref_same.stat().st_size == orig_size
    calls_b: list[dict[str, Any]] = []
    prompts_b: list[dict[str, Any]] = []
    model_b, _ = _make_fake_omnivoice_model(record_calls=calls_b, record_prompts=prompts_b)
    r_b = podgen.PodcastPipeline(
        config=cfg, provider=podgen.OmniVoiceProvider(model=model_b, prompt_loader=loader)
    ).run(script)
    assert r_b.cache_hits == 0
    assert r_b.cache_misses == 1
    assert len(prompts_b) == 1

    # (e) profile: .pt byte edit busts cache
    prof_pt = tmp_path / "voice.pt"
    prof_pt.write_text(json.dumps({"fake_omnivoice_prompt": "v1"}), encoding="utf-8")
    cfg_prof = podgen.PipelineConfig(
        output_path=tmp_path / "pr1.wav",
        cache_dir=cache_dir,
        voices={"Alex": podgen.VoiceProfile(mode="profile", profile_path=prof_pt)},
    )
    model_p1, _ = _make_fake_omnivoice_model()
    rp1 = podgen.PodcastPipeline(
        config=cfg_prof, provider=podgen.OmniVoiceProvider(model=model_p1, prompt_loader=loader)
    ).run(script)
    assert rp1.cache_misses == 1

    prof_pt.write_text(json.dumps({"fake_omnivoice_prompt": "v2"}), encoding="utf-8")
    model_p2, _ = _make_fake_omnivoice_model()
    rp2 = podgen.PodcastPipeline(
        config=cfg_prof, provider=podgen.OmniVoiceProvider(model=model_p2, prompt_loader=loader)
    ).run(script)
    assert rp2.cache_hits == 0
    assert rp2.cache_misses == 1


# ---------------------------------------------------------------------------
# 10. 500-word unpunctuated run-on + [laughter] + [B EY1 S] + ZHE2 (OmniVoice DI)
# ---------------------------------------------------------------------------


def test_t5_omnivoice_di_500_word_runon_plus_tags_chunking(tmp_path: Path) -> None:
    import podgen

    words = [f"word{i}" for i in range(500)]
    words.insert(120, "[laughter]")
    words.insert(250, "[B EY1 S]")
    words.insert(380, "ZHE2")
    runon = " ".join(words)

    script = write_script(tmp_path, "runon500.txt", f"Alex: {runon}\n")
    parsed = podgen.parse_script(script)
    report = podgen.validate_script(parsed)
    assert any(iss.code == "LONG_UNPUNCTUATED_TURN" for iss in report.issues)

    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    model, _ = _make_fake_omnivoice_model(record_calls=calls, record_prompts=prompts)
    out_wav = tmp_path / "runon.wav"
    res = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out_wav, no_cache=True),
        provider=podgen.OmniVoiceProvider(model=model),
    ).run(parsed)

    assert len(calls) >= 15
    for call in calls:
        text_arg = call["text"]
        assert isinstance(text_arg, str)
        assert _count_non_bracket_words(text_arg) <= 35
        assert call["pad_duration"] == 0.0
        assert isinstance(call["speed"], float)
    joined_calls = " ".join(str(c["text"]) for c in calls)
    assert "[laughter]" in joined_calls
    assert "[B EY1 S]" in joined_calls
    assert "ZHE2" in joined_calls
    assert -19.8 <= res.integrated_lufs <= -18.2
    assert res.true_peak_dbtp <= -1.0


# ---------------------------------------------------------------------------
# 11. #310 leading-CMU & <8-word / <16-CJK-char non-verbal warnings
# ---------------------------------------------------------------------------


def test_t5_310_leading_cmu_and_short_nonverbal_cjk_and_di_warnings(
    run_podgen, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import podgen

    s_punct_7 = write_script(
        tmp_path, "punct7.txt", "Alex: One two three four five six seven [laughter]!\n"
    )
    r_p7 = run_podgen(["validate", str(s_punct_7), "--strict"])
    assert r_p7.returncode == 1
    assert "NONVERBAL_SHORT_TURN" in r_p7.combined

    s_cjk_short = write_script(tmp_path, "cjk_short.txt", "小明: 你好[laughter]世界\n")
    r_cjk = run_podgen(["validate", str(s_cjk_short), "--strict"])
    assert r_cjk.returncode == 1
    assert "NONVERBAL_SHORT_TURN" in r_cjk.combined

    s_unlocked_cmu = write_script(
        tmp_path,
        "unlocked_cmu.md",
        (
            "---\n"
            "voices:\n"
            "  Alex:\n"
            "    mode: auto\n"
            "    lock_voice: false\n"
            "---\n"
            "Alex: [B EY1 S] ball.\n"
        ),
    )
    r_cmu = run_podgen(["validate", str(s_unlocked_cmu), "--strict"])
    assert r_cmu.returncode == 1
    assert "LEADING_CMU_BRACKET" in r_cmu.combined

    # Runtime OmniVoice DI: lock_voice=True skips leading-CMU Turn 1 for clean anchor
    s_locked_cmu = write_script(
        tmp_path,
        "locked_cmu.txt",
        (
            "Alex: [B EY1 S] ball is fun to play with friends.\n"
            "Alex: Today we discuss how anchor selection chooses clean calibration speech cleanly.\n"
        ),
    )
    prompts: list[dict[str, Any]] = []
    model, _ = _make_fake_omnivoice_model(record_prompts=prompts)
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=tmp_path / "locked_cmu.wav", no_cache=True),
        provider=podgen.OmniVoiceProvider(model=model),
    ).run(s_locked_cmu)
    assert len(prompts) == 1
    assert "[" not in (prompts[0]["ref_text"] or "")

    # Runtime lock_voice=False logs #310 and drone warnings
    s_runtime_warn = write_script(
        tmp_path,
        "runtime_warn.md",
        (
            "---\n"
            "voices:\n"
            "  Alex:\n"
            "    mode: auto\n"
            "    lock_voice: false\n"
            "---\n"
            "Alex: [B EY1 S] solo.\n"
            "Alex: [laughter] hi.\n"
        ),
    )
    model_w, _ = _make_fake_omnivoice_model()
    with caplog.at_level(logging.WARNING):
        podgen.PodcastPipeline(
            config=podgen.PipelineConfig(output_path=tmp_path / "rw.wav", no_cache=True),
            provider=podgen.OmniVoiceProvider(model=model_w),
        ).run(s_runtime_warn)
    assert "#310" in caplog.text
    assert "drone" in caplog.text.lower()


# ---------------------------------------------------------------------------
# 12. Missing assets fail-fast on generate (zero TTS / no output)
# ---------------------------------------------------------------------------


def test_t5_missing_assets_generate_fail_fast_zero_tts_and_no_output(
    run_podgen, tmp_path: Path
) -> None:
    import podgen

    s_plain = write_script(tmp_path, "plain.txt", "Alex: Asset failure check.\n")
    s_intro = write_script(tmp_path, "m_intro.txt", "Intro Music: missing_intro.wav\n\nAlex: Hi.\n")
    s_outro = write_script(tmp_path, "m_outro.txt", "Outro Music: missing_outro.wav\n\nAlex: Hi.\n")
    s_bg = write_script(tmp_path, "m_bg.txt", "Background Music: missing_bg.wav\n\nAlex: Hi.\n")
    s_sfx = write_script(tmp_path, "m_sfx.txt", "Alex: Hi.\n@sfx missing_sfx.wav\n")

    cases: list[tuple[list[str], str]] = [
        (["generate", str(s_intro), "--provider", "fake"], "missing_intro.wav"),
        (["generate", str(s_outro), "--provider", "fake"], "missing_outro.wav"),
        (["generate", str(s_bg), "--provider", "fake"], "missing_bg.wav"),
        (
            ["generate", str(s_plain), "--provider", "fake", "--intro-music", "cli_missing.wav"],
            "cli_missing.wav",
        ),
        (["generate", str(s_sfx), "--provider", "fake"], "missing_sfx.wav"),
        (
            ["generate", str(s_plain), "--provider", "fake", "--voice", "Alex=clone:no_ref.wav"],
            "no_ref.wav",
        ),
        (
            ["generate", str(s_plain), "--provider", "fake", "--voice", "Alex=profile:no_prof.pt"],
            "no_prof.pt",
        ),
    ]
    out_wav = tmp_path / "never_written.wav"
    for cmd_args, expected_name in cases:
        res = run_podgen([*cmd_args, "-o", str(out_wav)])
        assert res.returncode == 1
        assert expected_name in res.combined
        assert not out_wav.exists()

    # DI zero-load guarantee: model_loader is never called on missing asset
    spy_called = False

    def spy_loader(**_: Any) -> Any:
        nonlocal spy_called
        spy_called = True
        raise AssertionError("model_loader must not run when assets are missing")

    for bad_script in (s_intro, s_outro, s_bg, s_sfx):
        with pytest.raises(podgen.PodgenError):
            podgen.PodcastPipeline(
                config=podgen.PipelineConfig(output_path=out_wav, no_cache=True),
                provider=podgen.OmniVoiceProvider(model_loader=spy_loader),
            ).run(bad_script)
    assert spy_called is False


# ---------------------------------------------------------------------------
# 13. Dot-in-parent-dir, hidden dotfile, trailing dot & missing-ext paths
# ---------------------------------------------------------------------------


def test_t5_dot_in_parent_dir_hidden_dotfile_and_missing_ext_paths(
    run_podgen, tmp_path: Path
) -> None:
    dot_dir = tmp_path / "v2.0.dir"
    dot_dir.mkdir(parents=True, exist_ok=True)
    script = write_script(
        tmp_path,
        "dot.txt",
        "@chapter Intro\nAlex: Dot parent dir path handling test.\n",
    )
    out_wav = dot_dir / "my.episode.wav"
    cache_dir = dot_dir / ".podgen_cache"
    voices_dir = dot_dir / "voices"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--chapter-split",
            "--cache-dir",
            str(cache_dir),
            "--save-voices-dir",
            str(voices_dir),
            "-o",
            str(out_wav),
        ]
    ).assert_ok()

    assert out_wav.is_file()
    assert (dot_dir / "my.episode_01_intro.wav").is_file()
    assert (voices_dir / "Alex.pt").is_file()

    # Extensionless, hidden dotfile ('.wav' -> suffix==''), trailing dot ('ep.') fail BEFORE synthesis
    fresh_cache = tmp_path / "fresh_cache"
    for bad_out in (dot_dir / "no_ext", tmp_path / ".wav", dot_dir / "ep."):
        res_bad = run_podgen(
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--cache-dir",
                str(fresh_cache),
                "-o",
                str(bad_out),
            ]
        )
        assert res_bad.returncode == 1
        assert not fresh_cache.exists()

    res_aud = run_podgen(
        [
            "voice-create",
            "--provider",
            "fake",
            "--preset",
            "host_male",
            "-o",
            str(dot_dir / "voice.pt"),
            "--audition",
            str(dot_dir / "aud_no_ext"),
        ]
    )
    assert res_aud.returncode == 1


# ---------------------------------------------------------------------------
# 14. Comma-path --voice with multi-token speaker & legacy v1 '=' flags
# ---------------------------------------------------------------------------


def test_t5_comma_path_voice_spec_multi_token_speaker_and_legacy_v1_equals_hints(
    run_podgen, tmp_path: Path
) -> None:
    comma_dir = tmp_path / "dir,with,comma"
    ref_wav = write_ref_voice_wav(comma_dir / "ref.wav", duration_s=2.0, f0_hz=150.0)
    script = write_script(
        tmp_path,
        "comma_voice.txt",
        "Dr. Jane Smith: Testing comma path cloning and multi-token speaker.\n",
    )
    out_wav = tmp_path / "comma_out.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            f"Dr. Jane Smith=clone:{ref_wav}|ref_text=hello, world | part=2",
            "--no-cache",
            "-o",
            str(out_wav),
        ]
    ).assert_ok()
    info = read_audio_file(out_wav)
    assert info.duration_s > 0.5
    assert math.isfinite(independent_lufs(info.samples, info.sample_rate))

    for legacy_args in (
        ["-s=s.txt"],
        ["--script=s.txt"],
        ["--speaker-map=Alex=host_male"],
        ["--preview-voices=1"],
        ["--export-json=a.json"],
    ):
        res = run_podgen(legacy_args)
        assert res.returncode == 2
        assert "podgen generate" in res.combined


# ---------------------------------------------------------------------------
# 15. Invalid CLI parameter bounds (upper, lower, choices, non-numeric, voice-create)
# ---------------------------------------------------------------------------


def test_t5_invalid_cli_bounds_upper_lower_non_numeric_and_voice_create(
    run_podgen, tmp_path: Path
) -> None:
    script = write_script(tmp_path, "bounds.txt", "Alex: Bounds test.\n")
    out = tmp_path / "b.wav"
    invalid_gen_flags = [
        ["--pause-scale", "10.5"],
        ["--num-step", "257"],
        ["--guidance-scale", "-0.5"],
        ["--speed", "inf"],
        ["--target-lufs", "abc"],
        ["--device", "tpu"],
        ["--dtype", "fp8"],
        ["--sample-rate", "16000"],
        ["--sample-rate", "22050"],
        ["--channels", "quad"],
        ["--on-error", "ignore"],
    ]
    for flags in invalid_gen_flags:
        res = run_podgen(["generate", str(script), "--provider", "fake", *flags, "-o", str(out)])
        assert res.returncode == 2, f"Expected exit 2 for {flags}, got {res.returncode}"

    res_nan = run_podgen(
        ["generate", str(script), "--provider", "fake", "--speed", "nan", "-o", str(out)]
    )
    assert res_nan.returncode == 1
    assert "finite" in res_nan.combined.lower()

    for vc_flags in (
        ["--seed", "-1"],
        ["--device", "bogus"],
        ["--dtype", "float64"],
    ):
        res_vc = run_podgen(
            [
                "voice-create",
                "--provider",
                "fake",
                "--preset",
                "host_male",
                *vc_flags,
                "-o",
                str(tmp_path / "v.pt"),
            ]
        )
        assert res_vc.returncode == 2, f"Expected exit 2 for voice-create {vc_flags}"


# ---------------------------------------------------------------------------
# 16. --no-denoise anchor propagation & no double synthesis (Bug A regression)
# ---------------------------------------------------------------------------


def test_t5_no_denoise_cli_and_pipeline_respects_anchor_and_no_double_synth(
    run_podgen, tmp_path: Path
) -> None:
    import podgen

    script = write_script(
        tmp_path,
        "denoise_anchor.txt",
        "Alex: Twelve clean words inside Turn one to select it as Tier one anchor.\n",
    )
    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    model, _ = _make_fake_omnivoice_model(record_calls=calls, record_prompts=prompts)

    out_di = tmp_path / "di_nodenoise.wav"
    podgen.PodcastPipeline(
        config=podgen.PipelineConfig(output_path=out_di, denoise=False, no_cache=True),
        provider=podgen.OmniVoiceProvider(model=model),
    ).run(script)
    assert len(prompts) == 1
    assert len(calls) == 1
    assert calls[0]["denoise"] is False

    # CLI --no-denoise overrides frontmatter denoise: true
    fm = write_script(
        tmp_path,
        "fm_denoise.md",
        "---\ndenoise: true\n---\nAlex: Twelve clean words inside Turn one to select it as Tier one anchor.\n",
    )
    out_cli = tmp_path / "cli_nodenoise.wav"
    run_podgen(
        [
            "generate",
            str(fm),
            "--provider",
            "fake",
            "--no-denoise",
            "--no-cache",
            "-o",
            str(out_cli),
        ]
    ).assert_ok()
    assert out_cli.is_file()


# ---------------------------------------------------------------------------
# 17. >1 MiB FFmpeg PCM streaming, FFMETADATA1 special chars & mixed geometry
# ---------------------------------------------------------------------------


@pytest.mark.ffmpeg
def test_t5_long_over_1mib_ffmpeg_streaming_special_metadata_and_mixed_geometry(
    run_podgen, tmp_path: Path
) -> None:
    # Mixed geometry: 24k mono speech + 48k stereo intro + 44.1k mono bg -> auto 48 kHz stereo
    intro_48k = write_music_bed_wav(
        tmp_path / "intro_48k.wav", duration_s=1.0, sample_rate=48000, channels=2
    )
    bg_44k_mono = write_music_bed_wav(
        tmp_path / "bg_44k_mono.wav", duration_s=4.0, sample_rate=44100, channels=1
    )
    long_line = " ".join(["broadcast"] * 18)
    script = write_script(
        tmp_path,
        "long_stream.md",
        (
            "---\n"
            'title: "Ep = ; # \\\\ 1"\n'
            'author: "Host\\\\"\n'
            'description: "Desc Line 1 = ; #"\n'
            'language: "en"\n'
            "---\n"
            "@chapter Ch 1 = ; # \\\n"
            f"Alex: {long_line}.\n"
            "@chapter Ch 2; Part #2\n"
            f"Ben: {long_line}.\n"
            "@chapter Ch 3 Outro\n"
            f"Alex: {long_line}.\n"
        ),
    )

    for ext in ("mp3", "m4a"):
        out_file = tmp_path / f"stream_test.{ext}"
        run_podgen(
            [
                "generate",
                str(script),
                "--provider",
                "fake",
                "--intro-music",
                str(intro_48k),
                "--background-music",
                str(bg_44k_mono),
                "--no-cache",
                "-o",
                str(out_file),
            ]
        ).assert_ok()

        probe = probe_ffprobe(out_file)
        assert probe.sample_rate == 48000
        assert probe.channels == 2
        assert probe.duration_s >= 12.0  # >= 4.6 MiB raw float32 PCM (> 1 MiB multi-chunk!)
        assert probe.tags.get("title") == r"Ep = ; # \ 1"
        assert probe.tags.get("artist") == "Host\\"
        assert len(probe.chapters) == 3
        assert probe.chapters[0].title == "Ch 1 = ; # \\"
        assert probe.chapters[1].title == "Ch 2; Part #2"

        info = read_audio_file(out_file)
        assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 1.0
        assert independent_true_peak_dbtp(info.samples) <= -0.5
