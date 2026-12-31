"""Tier 4: Opaque-box end-to-end production workloads & live OmniVoice smoke test (8 tests)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.e2e.conftest import (
    estimate_dominant_f0_hz,
    estimate_ducking_delta_db,
    find_active_band_bounds_s,
    independent_lufs,
    independent_true_peak_dbtp,
    measure_band_rms_db,
    probe_ffprobe,
    read_audio_file,
    write_music_bed_wav,
    write_ref_voice_wav,
    write_script,
    write_sfx_wav,
    write_yaml,
)


def _make_fake_omnivoice_model(
    *,
    f0_hz: float = 155.0,
    record_calls: list[dict[str, Any]] | None = None,
    record_prompts: list[dict[str, Any]] | None = None,
) -> Any:
    """Build a pure-Python test double conforming to OmniVoiceModelProtocol."""

    class _FakePrompt:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save(self, path: Path | str) -> None:
            Path(path).write_text(json.dumps({"fake_omnivoice_prompt": self.tag}), encoding="utf-8")

        @classmethod
        def load(cls, path: Path | str) -> _FakePrompt:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls(str(data.get("fake_omnivoice_prompt", "loaded")))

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
            dur_s = max(0.45, min(6.0, (max(1, len(text_str.split())) * 0.28) / max(speed, 0.25)))
            n = round(dur_s * self.sampling_rate)
            t = np.arange(n, dtype=np.float64) / float(self.sampling_rate)
            phase = 2.0 * np.pi * f0_hz * t
            sig = (0.55 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)) * (
                0.55 + 0.45 * np.sin(2.0 * np.pi * 4.0 * t)
            )
            rms = float(np.sqrt(np.mean(sig**2)))
            if rms > 0.0:
                sig *= (10.0 ** (-20.0 / 20.0)) / rms
            return [np.clip(sig, -0.95, 0.95).astype(np.float32)]

    return _FakeOmniVoiceModel()


@pytest.mark.ffmpeg
def test_t4_workload_daily_tech_episode_mp3(run_podgen, tmp_path: Path) -> None:
    intro = write_music_bed_wav(tmp_path / "assets/intro.wav", duration_s=3.5, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "assets/bg.wav", duration_s=18.0, freqs_hz=(2500.0,))
    outro = write_music_bed_wav(tmp_path / "assets/outro.wav", duration_s=3.5, freqs_hz=(6000.0,))
    chime = write_sfx_wav(tmp_path / "assets/transition.wav", duration_s=0.35, freq_hz=3500.0)

    script = write_script(
        tmp_path,
        "daily_tech.md",
        (
            "---\n"
            'title: "Episode 104: Distributed Audio"\n'
            'show: "Systems Podcast"\n'
            'author: "Alex & Ben"\n'
            "date: 2026-12-12\n"
            f"intro_music: {intro.relative_to(tmp_path)}\n"
            f"background_music: {bg.relative_to(tmp_path)}\n"
            f"outro_music: {outro.relative_to(tmp_path)}\n"
            "voices:\n"
            "  Alex: host_male\n"
            "  Ben: cohost_female\n"
            "---\n"
            "@chapter Opening Banter\n"
            "Alex: Welcome back to Systems Podcast, where we break down production audio pipelines [laughter] every week.\n"
            "@pause 2.0s\n"
            "Ben: Today we examine how deterministic mastering keeps loudness steady across long shows.\n"
            "\n"
            f"@sfx {chime.relative_to(tmp_path)} gain=-4.0 mode=insert\n"
            "@chapter Core Architecture\n"
            "Alex: Everything starts with float32 buffers and zero-phase true-peak limiting.\n"
            "@chapter Final Takeaways\n"
            "Ben: Thanks for tuning in and remember to measure your broadcast loudness.\n"
        ),
    )

    out_mp3 = tmp_path / "dist" / "ep104.mp3"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_mp3)]).assert_ok()

    probe = probe_ffprobe(out_mp3)
    assert probe.codec_name == "mp3"
    assert probe.tags.get("title") == "Episode 104: Distributed Audio"
    assert probe.tags.get("album") == "Systems Podcast"
    assert [c.title for c in probe.chapters] == [
        "Opening Banter",
        "Core Architecture",
        "Final Takeaways",
    ]

    info = read_audio_file(out_mp3)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 1.0
    assert independent_true_peak_dbtp(info.samples) <= -0.5
    s_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    assert (
        estimate_ducking_delta_db(
            info.samples,
            info.sample_rate,
            speech_window=(s_start + 0.3, s_start + 1.4),
            pause_window=(s_start + 2.5, s_start + 3.6),
            music_band_hz=(2200.0, 2800.0),
        )
        >= 6.0
    )


@pytest.mark.ffmpeg
def test_t4_workload_multilingual_bilingual_interview_m4a(run_podgen, tmp_path: Path) -> None:
    write_music_bed_wav(tmp_path / "bg.wav", duration_s=15.0, freqs_hz=(6000.0,))
    script = write_yaml(
        tmp_path,
        "bilingual.yaml",
        {
            "metadata": {
                "title": "Global Voices",
                "show": "World Tech",
                "author": "Alex",
                "background_music": "bg.wav",
            },
            "voices": {
                "Alex": {"mode": "design", "preset": "host_male"},
                "Mei": {"mode": "design", "preset": "zh_female", "language": "zh"},
            },
            "items": [
                {"type": "chapter", "title": "English Intro"},
                {
                    "type": "turn",
                    "speaker": "Alex",
                    "text": "Welcome Mei to our bilingual interview episode.",
                },
                {"type": "chapter", "title": "Chinese Segment"},
                {
                    "type": "turn",
                    "speaker": "Mei",
                    "text": "大家好\uff0c很高兴参加今天的播客节目。",
                    "language": "zh",
                },
                {"type": "chapter", "title": "Spanish Encore"},
                {
                    "type": "turn",
                    "speaker": "Alex",
                    "text": "Muchas gracias por acompañarnos hoy.",
                    "language": "es",
                    "speed": 1.15,
                },
            ],
        },
    )
    out_m4a = tmp_path / "global.m4a"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out_m4a)]
    ).assert_ok()

    probe = probe_ffprobe(out_m4a)
    assert probe.codec_name == "aac"
    assert len(probe.chapters) == 3

    parts = sorted(tmp_path.glob("global_*.m4a"))
    assert len(parts) == 3
    sum_dur = sum(probe_ffprobe(p).duration_s for p in parts)
    assert abs(sum_dur - probe.duration_s) <= 0.15

    info = read_audio_file(out_m4a)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 1.0
    assert independent_true_peak_dbtp(info.samples) <= -0.5


def test_t4_workload_cloned_host_series_episode1_and_episode2(run_podgen, tmp_path: Path) -> None:
    ref_host = write_ref_voice_wav(tmp_path / "host_ref.wav", duration_s=4.0, f0_hz=138.0)
    saved_dir = tmp_path / "series_voices"

    ep1 = write_script(
        tmp_path,
        "ep1.txt",
        "@chapter Episode One\n"
        "Host: Welcome to Episode One of our cloned host series.\n"
        "Guest: Happy to be on the first episode.\n",
    )
    w1 = tmp_path / "ep1.wav"
    run_podgen(
        [
            "generate",
            str(ep1),
            "--provider",
            "fake",
            "--voice",
            f"Host=clone:{ref_host}|ref_text=Welcome to Episode One",
            "--voice",
            "Guest=cohost_female",
            "--save-voices-dir",
            str(saved_dir),
            "-o",
            str(w1),
        ],
        no_ffmpeg=True,
    ).assert_ok()

    host_pt = saved_dir / "Host.pt"
    assert host_pt.is_file()
    assert (saved_dir / "Guest.pt").is_file()
    i1 = read_audio_file(w1)
    assert i1.duration_s > 1.5

    # Measure Episode 1 Host-only clone output f0 before unlinking host_ref.wav
    ep1_host = write_script(
        tmp_path,
        "ep1_host.txt",
        "@chapter Episode One\nHost: Welcome to Episode One of our cloned host series.\n",
    )
    w1_host = tmp_path / "ep1_host.wav"
    run_podgen(
        [
            "generate",
            str(ep1_host),
            "--provider",
            "fake",
            "--voice",
            f"Host=clone:{ref_host}|ref_text=Welcome to Episode One",
            "-o",
            str(w1_host),
        ],
        no_ffmpeg=True,
    ).assert_ok()
    i1_host = read_audio_file(w1_host)
    f0_ep1_host = estimate_dominant_f0_hz(i1_host.samples, i1_host.sample_rate)
    assert f0_ep1_host > 90.0

    # Episode 2 uses Host.pt cleanly without needing ref_audio WAV
    ref_host.unlink()
    ep2 = write_script(
        tmp_path,
        "ep2.txt",
        "@chapter Episode Two\nHost: Welcome back to Episode Two using our saved speaker profile.\n",
    )
    w2 = tmp_path / "ep2.wav"
    run_podgen(
        [
            "generate",
            str(ep2),
            "--provider",
            "fake",
            "--voice",
            f"Host=profile:{host_pt}",
            "-o",
            str(w2),
        ],
        no_ffmpeg=True,
    ).assert_ok()

    i2 = read_audio_file(w2)
    assert abs(independent_lufs(i2.samples, i2.sample_rate) - (-19.0)) <= 0.8
    assert independent_true_peak_dbtp(i2.samples) <= -1.0
    f0_ep2 = estimate_dominant_f0_hz(i2.samples, i2.sample_rate)
    assert abs(f0_ep2 - f0_ep1_host) / f0_ep1_host <= 0.05


def test_t4_workload_json_pipeline_with_incremental_edit_and_ogg(
    run_podgen, tmp_path: Path
) -> None:
    txt_script = write_script(
        tmp_path,
        "draft.txt",
        (
            "Episode Title: Incremental JSON OGG\n\n"
            "@chapter One\n"
            "Alex: First turn establishes our speaker anchor cleanly.\n"
            "Ben: Second turn shares an important observation.\n"
            "@chapter Two\n"
            "Alex: Third turn wraps up the conversation.\n"
        ),
    )
    json_script = tmp_path / "episode.json"
    run_podgen(["validate", str(txt_script), "--export-json", str(json_script)]).assert_ok()

    cache_dir = tmp_path / "json_cache"
    ogg1 = tmp_path / "run1.ogg"
    run_podgen(
        [
            "generate",
            str(json_script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(ogg1),
        ],
        no_ffmpeg=True,
    ).assert_ok()

    turns_dir = cache_dir / "turns"
    r1_wavs = sorted(turns_dir.glob("*.wav"))
    assert len(r1_wavs) == 3
    past_ts = 1_700_000_000.0
    inodes: dict[Path, int] = {}
    for f in turns_dir.iterdir():
        os.utime(f, (past_ts, past_ts))
        inodes[f] = f.stat().st_ino

    # Edit turn 3 in JSON and re-render to OGG
    data = json.loads(json_script.read_text(encoding="utf-8"))
    turn_items = [it for it in data["items"] if it["type"] == "turn"]
    turn_items[2]["text"] = "Third turn has been refined before final OGG publishing."
    json_script.write_text(json.dumps(data, indent=2), encoding="utf-8")

    ogg2 = tmp_path / "run2.ogg"
    run_podgen(
        [
            "generate",
            str(json_script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(ogg2),
        ],
        no_ffmpeg=True,
    ).assert_ok()

    info2 = read_audio_file(ogg2)
    assert abs(independent_lufs(info2.samples, info2.sample_rate) - (-19.0)) <= 1.2
    assert len(list(turns_dir.glob("*.wav"))) == 4
    untouched = [w for w in r1_wavs if w.stat().st_ino == inodes[w]]
    assert len(untouched) >= 2


def test_t4_workload_resilient_production_with_custom_provider_api(tmp_path: Path) -> None:
    import podgen

    intro = write_music_bed_wav(tmp_path / "in.wav", duration_s=3.0, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=12.0, freqs_hz=(2500.0,))
    saved_dir = tmp_path / "saved_api_voices"

    class _ResilientWorkloadProvider:
        name = "resilient_workload"
        supports_native_speed = True
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key=f"pk_{speaker}",
                mode=profile.mode,
                payload={"speaker": speaker},
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            if "TRANSIENT_ERR" in request.text:
                raise podgen.TTSSynthesisError("Simulated GPU hiccup on turn 3")
            t = np.arange(round(1.4 * 24000), dtype=np.float64) / 24000.0
            f0 = 140.0 if request.speaker == "Alex" else 205.0
            sig = 0.2 * np.sin(2.0 * np.pi * f0 * t)
            return podgen.SynthesizedAudio(samples=sig.astype(np.float32), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text(json.dumps(handle.payload), encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "resilient.txt",
        (
            "@chapter Intro\n"
            "Alex: Welcome to our resilient production run.\n"
            "Ben: Turn two succeeds cleanly.\n"
            "Alex: Turn three hits TRANSIENT_ERR and turns into silence.\n"
            "@chapter Main Topic\n"
            "Ben: Turn four continues the discussion.\n"
            "Alex: Turn five adds key technical context.\n"
            "Ben: Turn six concludes the show.\n"
        ),
    )
    out = tmp_path / "resilient.wav"
    stages: list[str] = []
    cfg = podgen.PipelineConfig(
        output_path=out,
        intro_music=intro,
        background_music=bg,
        on_error="silence",
        chapter_split=True,
        save_voices_dir=saved_dir,
        no_cache=True,
    )
    res = podgen.PodcastPipeline(
        config=cfg,
        provider=_ResilientWorkloadProvider(),
        progress_callback=lambda ev: stages.append(ev.stage),
    ).run(script)

    assert len(res.errors) == 1
    assert len(res.chapters) == 2
    assert len(res.chapter_files) == 2
    assert "Alex" in res.saved_voice_profiles and "Ben" in res.saved_voice_profiles
    assert len(stages) >= 3
    info = read_audio_file(out)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


def test_t4_workload_no_ffmpeg_lossless_flac_mastering_and_split(
    run_podgen, tmp_path: Path
) -> None:
    intro = write_music_bed_wav(tmp_path / "in.wav", duration_s=3.0, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=15.0, freqs_hz=(2500.0,))
    outro = write_music_bed_wav(tmp_path / "out.wav", duration_s=3.0, freqs_hz=(6000.0,))
    sfx = write_sfx_wav(tmp_path / "sfx.wav", duration_s=0.3, freq_hz=3500.0)

    script = write_script(
        tmp_path,
        "lossless_prod.txt",
        (
            f"Intro Music: {intro.name}\n"
            f"Background Music: {bg.name}\n"
            f"Outro Music: {outro.name}\n\n"
            "@chapter Segment One\n"
            "Alex: Producing a complete lossless FLAC episode with zero ffmpeg dependency.\n"
            "@pause 2.2s\n"
            f"@sfx {sfx.name} gain=-4.0 mode=insert\n"
            "@chapter Segment Two\n"
            "Ben: Verifying chapter splits and broadcast true-peak compliance.\n"
        ),
    )
    out_flac = tmp_path / "master.flac"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out_flac)],
        no_ffmpeg=True,
    ).assert_ok()

    parts = sorted(tmp_path.glob("master_*.flac"))
    assert len(parts) == 2
    info = read_audio_file(out_flac)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0
    s_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    solo_intro_sfx_db = measure_band_rms_db(
        info.samples, info.sample_rate, 3200.0, 3800.0, start_s=0.2, end_s=1.2
    )
    peak_sfx_window_db = max(
        measure_band_rms_db(
            info.samples,
            info.sample_rate,
            3200.0,
            3800.0,
            start_s=float(t0),
            end_s=float(t0) + 0.30,
        )
        for t0 in np.arange(s_start, max(s_start + 0.1, info.duration_s - 0.30), 0.15)
    )
    assert peak_sfx_window_db > -30.0
    assert peak_sfx_window_db - solo_intro_sfx_db >= 20.0
    assert (
        estimate_ducking_delta_db(
            info.samples,
            info.sample_rate,
            speech_window=(s_start + 0.3, s_start + 1.3),
            pause_window=(s_start + 2.6, s_start + 3.6),
            music_band_hz=(2200.0, 2800.0),
        )
        >= 6.0
    )


def test_t4_workload_omnivoice_di_full_production_script(tmp_path: Path) -> None:
    import podgen

    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_calls=calls, record_prompts=prompts)
    provider = podgen.OmniVoiceProvider(model=model)

    long_unpunctuated = " ".join(["architecture"] * 45)
    script = write_script(
        tmp_path,
        "omni_prod.txt",
        (
            "@chapter Intro\n"
            "Alex: Welcome to a complete OmniVoice production test with clean English anchoring words.\n"
            "Ben: Thanks Alex, I am excited to test multi-speaker locking and tag handling today.\n"
            "@chapter Deep Dive\n"
            "@lang es\n"
            "Alex: Ahora hablamos en español y comprobamos la adaptación de acento.\n"
            "@lang reset\n"
            f"Ben: {long_unpunctuated}\n"
            "Alex: And we can also pronounce [B EY1 S] properly and add [laughter] mid-sentence cleanly.\n"
        ),
    )
    out_wav = tmp_path / "omni_prod.wav"
    cache_dir = tmp_path / "omni_cache"
    cfg = podgen.PipelineConfig(
        output_path=out_wav,
        voices={
            "Alex": podgen.VoiceProfile(mode="design", preset="host_male"),
            "Ben": podgen.VoiceProfile(mode="design", preset="cohost_female"),
        },
        cache_dir=cache_dir,
    )
    res = podgen.PodcastPipeline(config=cfg, provider=provider).run(script)

    assert len(prompts) == 2
    assert len(res.chapters) == 2
    assert (cache_dir / "prompts").is_dir()
    assert len(list((cache_dir / "prompts").glob("*.pt"))) == 2
    info = read_audio_file(out_wav)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0


@pytest.mark.omnivoice
def test_t4_omnivoice_real_weights_smoke(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "omnivoice_smoke.txt",
        (
            "Episode Title: Live OmniVoice Smoke\n\n"
            "Alex: Hello listeners, this is a live OmniVoice smoke test.\n"
            "Ben: Everything is working cleanly end to end.\n"
        ),
    )
    out_wav = tmp_path / "omnivoice_smoke.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "omnivoice",
            "--device",
            "auto",
            "--dtype",
            "auto",
            "--num-step",
            "8",
            "-o",
            str(out_wav),
        ],
        timeout=600.0,
    ).assert_ok()

    info = read_audio_file(out_wav)
    assert info.sample_rate == 24000
    assert info.channels == 1
    assert info.duration_s > 1.5
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-19.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0
