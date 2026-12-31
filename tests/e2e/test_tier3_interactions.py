"""Tier 3: Opaque-box pairwise cross-feature interaction E2E tests (18 tests)."""

from __future__ import annotations

import json
import math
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
            sig = 0.20 * np.sin(2.0 * np.pi * f0_hz * t)
            return [sig.astype(np.float32)]

    return _FakeOmniVoiceModel()


def test_t3_6_level_precedence_speed_no_cli_clobber(run_podgen, tmp_path: Path) -> None:
    line = "A long enough sentence to clearly distinguish speed differences across levels."
    s_fm = write_script(
        tmp_path,
        "fm_speed.md",
        (
            "---\n"
            "speed: 0.75\n"
            "voices:\n"
            "  Alex:\n"
            "    mode: design\n"
            "    preset: host_male\n"
            "  Ben:\n"
            "    mode: design\n"
            "    preset: cohost_female\n"
            "    speed: 1.5\n"
            "---\n"
            f"Alex: {line}\n"
        ),
    )
    w_env = tmp_path / "env.wav"
    w_fm = tmp_path / "fm.wav"
    w_cli = tmp_path / "cli.wav"

    # Env speed=1.4 on plain script vs frontmatter speed=0.75 without CLI --speed (must NOT clobber!)
    s_plain = write_script(tmp_path, "plain.txt", f"Alex: {line}\n")
    run_podgen(
        ["generate", str(s_plain), "--provider", "fake", "-o", str(w_env)],
        env={"PODGEN_SPEED": "1.4"},
    ).assert_ok()
    run_podgen(
        ["generate", str(s_fm), "--provider", "fake", "-o", str(w_fm)],
        env={"PODGEN_SPEED": "1.4"},
    ).assert_ok()
    run_podgen(
        ["generate", str(s_fm), "--provider", "fake", "--speed", "1.6", "-o", str(w_cli)],
        env={"PODGEN_SPEED": "1.4"},
    ).assert_ok()

    d_env = read_audio_file(w_env).duration_s
    d_fm = read_audio_file(w_fm).duration_s
    d_cli = read_audio_file(w_cli).duration_s
    assert d_fm > d_env * 1.4  # frontmatter 0.75 beat env 1.4 despite omitted CLI --speed
    assert d_cli < d_fm * 0.65  # explicit CLI --speed 1.6 beat frontmatter 0.75

    # VoiceProfile.speed (1.5) beats CLI --speed (0.8), and @speed 2.0 beats VoiceProfile.speed
    s_ben = write_script(
        tmp_path,
        "ben_only.md",
        (
            "---\n"
            "voices:\n"
            "  Ben:\n"
            "    mode: design\n"
            "    preset: cohost_female\n"
            "    speed: 1.5\n"
            "---\n"
            f"Ben: {line}\n"
        ),
    )
    s_dir = write_script(
        tmp_path,
        "dir_only.md",
        (
            "---\n"
            "voices:\n"
            "  Ben:\n"
            "    mode: design\n"
            "    preset: cohost_female\n"
            "    speed: 1.5\n"
            "---\n"
            "@speed 2.5\n"
            f"Ben: {line}\n"
        ),
    )
    w_vp = tmp_path / "vp.wav"
    w_dir = tmp_path / "dir.wav"
    run_podgen(
        ["generate", str(s_ben), "--provider", "fake", "--speed", "0.8", "-o", str(w_vp)]
    ).assert_ok()
    run_podgen(
        ["generate", str(s_dir), "--provider", "fake", "--speed", "0.8", "-o", str(w_dir)]
    ).assert_ok()
    assert read_audio_file(w_dir).duration_s < read_audio_file(w_vp).duration_s * 0.8


def test_t3_6_level_precedence_lufs_and_voice_sources(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "prec_lufs.md",
        (
            "---\n"
            "target_lufs: -21.0\n"
            "voices:\n"
            "  Alex: host_male\n"
            "---\n"
            "Alex: Precedence check for target LUFS and voice source hierarchy.\n"
        ),
    )
    cast = write_yaml(tmp_path, "cast.yaml", {"Alex": "deep_male"})
    w_fm = tmp_path / "fm.wav"
    w_cli = tmp_path / "cli.wav"

    # Env -14 must NOT beat frontmatter -21 when CLI --target-lufs is omitted
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--voices", str(cast), "-o", str(w_fm)],
        env={"PODGEN_TARGET_LUFS": "-14.0"},
    ).assert_ok()
    # Explicit CLI --target-lufs -15 + --voice override must beat frontmatter & cast
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voices",
            str(cast),
            "--voice",
            "Alex=elder_narrator",
            "--target-lufs",
            "-15.0",
            "-o",
            str(w_cli),
        ],
        env={"PODGEN_TARGET_LUFS": "-14.0"},
    ).assert_ok()

    assert abs(independent_lufs(read_audio_file(w_fm).samples, 24000) - (-21.0)) <= 0.8
    assert abs(independent_lufs(read_audio_file(w_cli).samples, 24000) - (-15.0)) <= 0.8


def test_t3_multispeaker_lang_speed_with_anchor_and_clone_di(tmp_path: Path) -> None:
    import podgen

    calls: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    model = _make_fake_omnivoice_model(record_calls=calls, record_prompts=prompts)
    provider = podgen.OmniVoiceProvider(model=model)

    script = write_script(
        tmp_path,
        "multi_lang.txt",
        (
            "Alex: Welcome to our multi speaker episode with enough clean English words.\n"
            "Ben: Glad to join you today with a clean English opening turn of my own.\n"
            "@lang es\n"
            "@speed 1.3\n"
            "Alex: Ahora hablamos en español con velocidad ajustada.\n"
            "@lang reset\n"
            "Ben: Back to English at speed one point three.\n"
        ),
    )
    out = tmp_path / "multi_lang.wav"
    cfg = podgen.PipelineConfig(
        output_path=out,
        voices={
            "Alex": podgen.VoiceProfile(mode="design", preset="host_male"),
            "Ben": podgen.VoiceProfile(mode="design", preset="cohost_female"),
        },
        no_cache=True,
    )
    podgen.PodcastPipeline(config=cfg, provider=provider).run(script)

    # Exactly 2 VoiceClonePrompts locked (1 per speaker)
    assert len(prompts) == 2
    # Spanish turn strips EN accent; speed coerced to float 1.3
    es_calls = [c for c in calls if "Ahora hablamos" in str(c["text"])]
    assert len(es_calls) == 1
    assert es_calls[0].get("speed") == pytest.approx(1.3)
    assert "american accent" not in str(es_calls[0].get("instruct") or "").lower()


def test_t3_intro_bg_outro_and_sfx_insert_full_mix(run_podgen, tmp_path: Path) -> None:
    intro = write_music_bed_wav(tmp_path / "intro.wav", duration_s=3.5, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=15.0, freqs_hz=(2500.0,))
    outro = write_music_bed_wav(tmp_path / "outro.wav", duration_s=3.5, freqs_hz=(6000.0,))
    chime = write_sfx_wav(tmp_path / "chime.wav", duration_s=0.35, freq_hz=3500.0)

    script = write_script(
        tmp_path,
        "full_mix.txt",
        (
            f"Intro Music: {intro.name}\n"
            f"Background Music: {bg.name}\n"
            f"Outro Music: {outro.name}\n\n"
            "Alex: Opening speech turn with plenty of vocal energy for ducking verification.\n"
            "@pause 2.2s\n"
            f"@sfx {chime.name} gain=-3.0 mode=insert\n"
            "Ben: Closing speech turn before the outro swells to the end.\n"
        ),
    )
    out = tmp_path / "full_mix.wav"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out)]).assert_ok()
    info = read_audio_file(out)

    assert info.sample_rate == 44100 and info.channels == 2
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0
    # Zero intro + bg clash in solo intro
    assert (
        measure_band_rms_db(info.samples, info.sample_rate, 2200.0, 2800.0, start_s=0.2, end_s=1.2)
        < -45.0
    )
    # Chime 3500 Hz present (localized sliding 0.35s window vs solo intro baseline)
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
            end_s=float(t0) + 0.35,
        )
        for t0 in np.arange(s_start, max(s_start + 0.1, info.duration_s - 0.35), 0.15)
    )
    assert peak_sfx_window_db > -30.0
    assert peak_sfx_window_db - solo_intro_sfx_db >= 20.0
    # Ducking of 2500 Hz bg music during speech vs pause
    delta = estimate_ducking_delta_db(
        info.samples,
        info.sample_rate,
        speech_window=(s_start + 0.3, s_start + 1.3),
        pause_window=(s_start + 2.7, s_start + 3.7),
        music_band_hz=(2200.0, 2800.0),
    )
    assert delta >= 6.0


@pytest.mark.ffmpeg
def test_t3_intro_bg_outro_and_sfx_overlay_with_chapters(run_podgen, tmp_path: Path) -> None:
    intro = write_music_bed_wav(tmp_path / "intro.wav", duration_s=3.5, freqs_hz=(6000.0,))
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=15.0, freqs_hz=(2500.0,))
    outro = write_music_bed_wav(tmp_path / "outro.wav", duration_s=3.5, freqs_hz=(6000.0,))
    chime = write_sfx_wav(tmp_path / "ov.wav", duration_s=0.3, freq_hz=3500.0)

    script = write_script(
        tmp_path,
        "ov_mix.txt",
        (
            f"Intro Music: {intro.name}\n"
            f"Background Music: {bg.name}\n"
            f"Outro Music: {outro.name}\n\n"
            "@chapter Part One\n"
            "Alex: First chapter speech shifted by intro music.\n"
            "@chapter Part Two\n"
            f"@sfx {chime.name} gain=-4.0 mode=overlay\n"
            "Ben: Second chapter starts right when overlay chime plays.\n"
        ),
    )
    out_mp3 = tmp_path / "ov_mix.mp3"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(out_mp3)]).assert_ok()

    probe = probe_ffprobe(out_mp3)
    info = read_audio_file(out_mp3)
    speech_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    assert len(probe.chapters) == 2
    assert abs(probe.chapters[0].start_s - speech_start) <= 0.10
    assert probe.chapters[0].start_s >= 1.5  # shifted past intro solo region
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 1.0
    assert independent_true_peak_dbtp(info.samples) <= -0.5


def test_t3_cache_turn7_edit_reuses_prompt_and_turn1_6(run_podgen, tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    turns = [
        f"Alex: Turn {i} has clean stable dialogue text for podcast cache testing."
        for i in range(1, 9)
    ]
    script_path = write_script(tmp_path, "eight.txt", "\n".join(turns) + "\n")
    run_podgen(
        [
            "generate",
            str(script_path),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(tmp_path / "r1.wav"),
        ]
    ).assert_ok()

    turns_dir = cache_dir / "turns"
    prompts_dir = cache_dir / "prompts"
    r1_wavs = sorted(turns_dir.glob("*.wav"))
    r1_pts = sorted(prompts_dir.glob("*.pt"))
    assert len(r1_wavs) == 8
    assert len(r1_pts) == 1

    past_ts = 1_700_000_000.0
    inodes: dict[Path, int] = {}
    for f in list(turns_dir.iterdir()) + list(prompts_dir.iterdir()):
        os.utime(f, (past_ts, past_ts))
        inodes[f] = f.stat().st_ino

    # Edit Turn 7 only
    turns[6] = "Alex: Turn 7 has brand new edited dialogue text for Run two."
    write_script(tmp_path, "eight.txt", "\n".join(turns) + "\n")
    run_podgen(
        [
            "generate",
            str(script_path),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(tmp_path / "r2.wav"),
        ]
    ).assert_ok()

    r2_wavs = sorted(turns_dir.glob("*.wav"))
    assert len(r2_wavs) == 9  # 8 old + 1 new for Turn 7
    # Prompt .pt and untouched 7 turn WAVs keep backdated mtime
    assert r1_pts[0].stat().st_ino == inodes[r1_pts[0]]
    untouched = [w for w in r1_wavs if w.stat().st_ino == inodes[w]]
    assert len(untouched) >= 7


def test_t3_cache_turn0_insertion_with_new_speaker_cara(run_podgen, tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    base_lines = [
        "Alex: Turn one by Alex.",
        "Ben: Turn two by Ben.",
        "Alex: Turn three by Alex.",
        "Ben: Turn four by Ben.",
    ]
    script_path = write_script(tmp_path, "insert0.txt", "\n".join(base_lines) + "\n")
    run_podgen(
        [
            "generate",
            str(script_path),
            "--provider",
            "fake",
            "--voice",
            "Alex=host_male",
            "--voice",
            "Ben=cohost_female",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(tmp_path / "r1.wav"),
        ]
    ).assert_ok()

    turns_dir = cache_dir / "turns"
    prompts_dir = cache_dir / "prompts"
    r1_wavs = sorted(turns_dir.glob("*.wav"))
    r1_pts = sorted(prompts_dir.glob("*.pt"))
    assert len(r1_wavs) == 4
    assert len(r1_pts) == 2

    past_ts = 1_700_000_000.0
    inodes: dict[Path, int] = {}
    for f in list(turns_dir.iterdir()) + list(prompts_dir.iterdir()):
        os.utime(f, (past_ts, past_ts))
        inodes[f] = f.stat().st_ino

    # Insert new Turn 0 by new speaker Cara
    new_lines = ["Cara: Brand new opening announcement from Cara!", *base_lines]
    write_script(tmp_path, "insert0.txt", "\n".join(new_lines) + "\n")
    run_podgen(
        [
            "generate",
            str(script_path),
            "--provider",
            "fake",
            "--voice",
            "Cara=elder_narrator",
            "--voice",
            "Alex=host_male",
            "--voice",
            "Ben=cohost_female",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(tmp_path / "r2.wav"),
        ]
    ).assert_ok()

    # Original 4 WAVs and 2 prompts untouched; exactly +1 turn WAV and +1 prompt for Cara
    assert len(list(turns_dir.glob("*.wav"))) == 5
    assert len(list(prompts_dir.glob("*.pt"))) == 3
    for f in r1_wavs + r1_pts:
        assert f.stat().st_ino == inodes[f]


def test_t3_cache_ref_audio_byte_edit_invalidates_prompt_and_turns(
    run_podgen, tmp_path: Path
) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    ref_wav = write_ref_voice_wav(tmp_path / "ref.wav", duration_s=3.0, f0_hz=125.0)
    script = write_script(tmp_path, "clone_cache.txt", "Alex: Cloned voice consistency line.\n")
    out1 = tmp_path / "c1.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "--voice",
            f"Alex=clone:{ref_wav}|ref_text=Hello world",
            "-o",
            str(out1),
        ]
    ).assert_ok()
    info1 = read_audio_file(out1)
    assert info1.duration_s > 0.5

    # Overwrite exact same path with different audio bytes (f0=225 Hz)
    write_ref_voice_wav(ref_wav, duration_s=3.0, f0_hz=225.0)
    out2 = tmp_path / "c2.wav"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "--voice",
            f"Alex=clone:{ref_wav}|ref_text=Hello world",
            "-o",
            str(out2),
        ]
    ).assert_ok()
    info2 = read_audio_file(out2)

    assert len(list((cache_dir / "prompts").glob("*.pt"))) == 2
    assert len(list((cache_dir / "turns").glob("*.wav"))) == 2
    assert info2.duration_s > 0.5
    assert math.isfinite(independent_lufs(info2.samples, info2.sample_rate))


def test_t3_cache_prompt_pt_deletion_recovery(run_podgen, tmp_path: Path) -> None:
    cache_dir = tmp_path / ".podgen_cache"
    lines = [
        "Alex: Turn one anchors Alex voice cleanly with plenty of words.",
        "Alex: Turn two remains unchanged.",
        "Alex: Turn three remains unchanged.",
        "Alex: Turn four will be modified after deleting prompt file.",
    ]
    script = write_script(tmp_path, "pt_del.txt", "\n".join(lines) + "\n")
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--cache-dir",
            str(cache_dir),
            "-o",
            str(tmp_path / "r1.wav"),
        ]
    ).assert_ok()

    turns_dir = cache_dir / "turns"
    prompts_dir = cache_dir / "prompts"
    r1_wavs = sorted(turns_dir.glob("*.wav"))
    assert len(r1_wavs) == 4
    past_ts = 1_700_000_000.0
    inodes: dict[Path, int] = {}
    for f in turns_dir.iterdir():
        os.utime(f, (past_ts, past_ts))
        inodes[f] = f.stat().st_ino

    # Delete .pt prompt files while keeping turns/ intact
    for p in prompts_dir.iterdir():
        p.unlink()

    lines[3] = "Alex: Turn four edited after prompt deletion."
    write_script(tmp_path, "pt_del.txt", "\n".join(lines) + "\n")
    out2 = tmp_path / "r2.wav"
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

    # Prompt .pt was recreated and Turns 1..3 WAVs were NOT re-synthesized
    assert len(list(prompts_dir.glob("*.pt"))) == 1
    untouched = [w for w in r1_wavs if w.stat().st_ino == inodes[w]]
    assert len(untouched) >= 3
    assert read_audio_file(out2).duration_s > 2.0


def test_t3_voice_create_save_voices_dir_and_cross_episode_reuse(
    run_podgen, tmp_path: Path
) -> None:
    ep1 = write_script(
        tmp_path,
        "ep1.txt",
        "Alex: Episode one speech by Alex.\nBen: Episode one speech by Ben.\n",
    )
    saved_dir = tmp_path / "saved_voices"
    w1 = tmp_path / "ep1.wav"
    run_podgen(
        [
            "generate",
            str(ep1),
            "--provider",
            "fake",
            "--voice",
            "Alex=deep_male",
            "--voice",
            "Ben=bright_female",
            "--save-voices-dir",
            str(saved_dir),
            "-o",
            str(w1),
        ]
    ).assert_ok()

    alex_pt = saved_dir / "Alex.pt"
    ben_pt = saved_dir / "Ben.pt"
    assert alex_pt.is_file() and ben_pt.is_file()

    # Episode 2 with only Alex reusing saved profile matches Alex's f0
    ep1_alex = write_script(tmp_path, "ep1_a.txt", "Alex: Episode one speech by Alex.\n")
    ep2_alex = write_script(
        tmp_path, "ep2_a.txt", "Alex: Brand new script reusing saved profile.\n"
    )
    w_ref = tmp_path / "ep1_a.wav"
    w_reuse = tmp_path / "ep2_a.wav"
    run_podgen(
        [
            "generate",
            str(ep1_alex),
            "--provider",
            "fake",
            "--voice",
            "Alex=deep_male",
            "-o",
            str(w_ref),
        ]
    ).assert_ok()
    run_podgen(
        [
            "generate",
            str(ep2_alex),
            "--provider",
            "fake",
            "--voice",
            f"Alex=profile:{alex_pt}",
            "-o",
            str(w_reuse),
        ]
    ).assert_ok()

    f0_ref = estimate_dominant_f0_hz(read_audio_file(w_ref).samples, 24000)
    f0_reuse = estimate_dominant_f0_hz(read_audio_file(w_reuse).samples, 24000)
    assert abs(f0_reuse - f0_ref) / f0_ref <= 0.05


def test_t3_lossless_json_roundtrip_preserves_directives_and_audio(
    run_podgen, tmp_path: Path
) -> None:
    sfx = write_sfx_wav(tmp_path / "ding.wav")
    md = write_script(
        tmp_path,
        "rt.md",
        (
            "---\n"
            'title: "Roundtrip"\n'
            "target_lufs: -17.5\n"
            "voices:\n"
            "  Alex: host_male\n"
            "---\n"
            "@chapter One\n"
            "Alex: First turn normal.\n"
            "@speed 1.4\n"
            "@lang es\n"
            "Alex: Segundo turno rápido.\n"
            "@speed reset\n"
            "@lang reset\n"
            "@pause 0.6s\n"
            f"@sfx {sfx.name} gain=-6.0 mode=insert\n"
            "Alex: Final turn.\n"
        ),
    )
    rt_json = tmp_path / "rt.json"
    run_podgen(["validate", str(md), "--export-json", str(rt_json)]).assert_ok()

    parsed_json = json.loads(rt_json.read_text(encoding="utf-8"))
    turns = [it for it in parsed_json["items"] if it["type"] == "turn"]
    assert turns[1]["speed"] == pytest.approx(1.4)
    assert turns[1]["language"] == "es"
    assert turns[2]["speed"] is None and turns[2]["language"] is None

    w_md = tmp_path / "from_md.wav"
    w_js = tmp_path / "from_json.wav"
    run_podgen(
        ["generate", str(md), "--provider", "fake", "--seed", "7", "-o", str(w_md)]
    ).assert_ok()
    run_podgen(
        ["generate", str(rt_json), "--provider", "fake", "--seed", "7", "-o", str(w_js)]
    ).assert_ok()

    i_md, i_js = read_audio_file(w_md), read_audio_file(w_js)
    assert abs(i_md.duration_s - i_js.duration_s) <= 0.05
    assert (
        abs(
            independent_lufs(i_md.samples, i_md.sample_rate)
            - independent_lufs(i_js.samples, i_js.sample_rate)
        )
        <= 0.1
    )


def test_t3_chapter_split_with_intro_outro_and_sfx_insert_parity(
    run_podgen, tmp_path: Path
) -> None:
    intro = write_music_bed_wav(tmp_path / "in.wav", duration_s=3.0)
    outro = write_music_bed_wav(tmp_path / "out.wav", duration_s=3.0)
    sfx = write_sfx_wav(tmp_path / "chime.wav", duration_s=0.35)
    script = write_script(
        tmp_path,
        "split_mix.txt",
        (
            f"Intro Music: {intro.name}\n"
            f"Outro Music: {outro.name}\n\n"
            "Alex: Opening words before chapter one.\n"
            "@chapter Segment One\n"
            f"@sfx {sfx.name} gain=-6.0 mode=insert\n"
            "Ben: Discussion in segment one.\n"
            "@chapter Segment Two\n"
            "Alex: Closing remarks in segment two.\n"
        ),
    )
    out_wav = tmp_path / "ep.wav"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out_wav)]
    ).assert_ok()

    parts = sorted(tmp_path.glob("ep_*.wav"))
    assert len(parts) == 3
    full_dur = read_audio_file(out_wav).duration_s
    part_sum = sum(read_audio_file(p).duration_s for p in parts)
    assert abs(part_sum - full_dur) <= 0.15


@pytest.mark.ffmpeg
def test_t3_chapter_split_mp3_and_ffprobe_chapter_parity(run_podgen, tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        "mp3_split.txt",
        (
            "Episode Title: Split Parity\n\n"
            "@chapter Alpha\n"
            "Alex: Alpha chapter dialogue with several words.\n"
            "@chapter Beta\n"
            "Ben: Beta chapter dialogue with several words.\n"
        ),
    )
    out_mp3 = tmp_path / "ep.mp3"
    run_podgen(
        ["generate", str(script), "--provider", "fake", "--chapter-split", "-o", str(out_mp3)]
    ).assert_ok()

    probe = probe_ffprobe(out_mp3)
    parts = sorted(tmp_path.glob("ep_*.mp3"))
    assert len(parts) == len(probe.chapters) == 2
    for ch, part in zip(probe.chapters, parts, strict=True):
        ch_dur = ch.end_s - ch.start_s
        part_dur = probe_ffprobe(part).duration_s
        assert abs(part_dur - ch_dur) <= 0.15


def test_t3_env_cache_dir_and_save_voices_dir_together(run_podgen, tmp_path: Path) -> None:
    script = write_script(tmp_path, "combo.txt", "Alex: Env cache plus save voices.\n")
    (tmp_path / ".env").write_text(
        "PODGEN_PROVIDER=fake\nPODGEN_CACHE_DIR=custom_dotenv_cache\n",
        encoding="utf-8",
    )
    saved = tmp_path / "exported_voices"
    out = tmp_path / "combo.wav"
    run_podgen(
        ["generate", str(script), "--save-voices-dir", str(saved), "-o", str(out)],
        cwd=tmp_path,
    ).assert_ok()
    assert (tmp_path / "custom_dotenv_cache" / "turns").is_dir()
    assert (saved / "Alex.pt").is_file()
    assert not (tmp_path / ".podgen_cache").exists()


def test_t3_wsola_speed_plus_music_ducking_and_mastering(tmp_path: Path) -> None:
    import podgen

    ref = write_ref_voice_wav(tmp_path / "ref_w.wav", duration_s=2.4, f0_hz=155.0)
    arr = read_audio_file(ref).samples[:, 0].copy()
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=10.0, freqs_hz=(6000.0,))

    class _NonNativeProvider:
        name = "non_native_combo"
        supports_native_speed = False
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="k",
                mode=profile.mode,
                payload="k",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            return podgen.SynthesizedAudio(samples=arr.copy(), sample_rate=24000)

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "wsola_mix.txt",
        "Alex: Turn one.\n@pause 2.0s\nAlex: Turn two.\n",
    )
    out = tmp_path / "wsola_mix.wav"
    cfg = podgen.PipelineConfig(
        output_path=out,
        speed=1.3,
        background_music=bg,
        no_cache=True,
    )
    podgen.PodcastPipeline(config=cfg, provider=_NonNativeProvider()).run(script)
    info = read_audio_file(out)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8
    assert independent_true_peak_dbtp(info.samples) <= -1.0
    assert abs(estimate_dominant_f0_hz(info.samples, info.sample_rate) - 155.0) / 155.0 <= 0.05
    s_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    delta = estimate_ducking_delta_db(
        info.samples,
        info.sample_rate,
        speech_window=(s_start + 0.2, s_start + 1.2),
        pause_window=(s_start + 2.1, s_start + 3.2),
    )
    assert delta >= 6.0


def test_t3_on_error_skip_plus_chapter_split_and_music(tmp_path: Path) -> None:
    import podgen

    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=8.0, freqs_hz=(6000.0,))

    class _SkipProvider:
        name = "skip_combo"
        supports_native_speed = True
        sample_rate = 24000

        @classmethod
        def is_available(cls) -> bool:
            return True

        def prepare_voice(self, speaker: str, profile: Any, **kwargs: Any) -> Any:
            return podgen.VoiceHandle(
                speaker=speaker,
                provider_name=self.name,
                prompt_key="k",
                mode=profile.mode,
                payload="k",
            )

        def synthesize(self, request: Any, voice_handle: Any = None) -> Any:
            if "FAIL" in request.text:
                raise podgen.TTSSynthesisError("Skipped turn")
            t = np.arange(24000, dtype=np.float64) / 24000.0
            return podgen.SynthesizedAudio(
                samples=(0.15 * np.sin(2.0 * np.pi * 155.0 * t)).astype(np.float32),
                sample_rate=24000,
            )

        def save_voice_handle(self, handle: Any, path: Path) -> None:
            path.write_text("k", encoding="utf-8")

        def list_presets(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            return None

    script = write_script(
        tmp_path,
        "skip_split.txt",
        (
            "@chapter One\n"
            "Alex: First turn okay.\n"
            "Alex: Second turn FAIL.\n"
            "@chapter Two\n"
            "Ben: Third turn okay.\n"
        ),
    )
    out = tmp_path / "ep.wav"
    res = podgen.PodcastPipeline(
        config=podgen.PipelineConfig(
            output_path=out,
            on_error="skip",
            chapter_split=True,
            background_music=bg,
            no_cache=True,
        ),
        provider=_SkipProvider(),
    ).run(script)
    assert len(res.errors) == 1
    assert len(res.chapter_files) == 2
    info = read_audio_file(out)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 0.8


@pytest.mark.ffmpeg
def test_t3_yaml_script_plus_cli_voice_override_and_flac_export(run_podgen, tmp_path: Path) -> None:
    script = write_yaml(
        tmp_path,
        "show.yaml",
        {
            "metadata": {"title": "YAML FLAC", "show": "Show", "author": "Alex"},
            "voices": {"Alex": "host_male"},
            "items": [
                {"type": "chapter", "title": "Main"},
                {"type": "turn", "speaker": "Alex", "text": "Voice overridden via CLI."},
            ],
        },
    )
    w_yaml = tmp_path / "yaml_voice.flac"
    w_cli = tmp_path / "cli_voice.flac"
    run_podgen(["generate", str(script), "--provider", "fake", "-o", str(w_yaml)]).assert_ok()
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--voice",
            "Alex=elder_narrator",
            "-o",
            str(w_cli),
        ]
    ).assert_ok()

    probe = probe_ffprobe(w_cli)
    assert probe.codec_name == "flac"
    assert [c.title for c in probe.chapters] == ["Main"]
    f0_yaml = estimate_dominant_f0_hz(read_audio_file(w_yaml).samples, 24000)
    f0_cli = estimate_dominant_f0_hz(read_audio_file(w_cli).samples, 24000)
    assert abs(f0_cli - f0_yaml) > 1.0


def test_t3_no_ffmpeg_native_ogg_with_chapters_and_ducking(run_podgen, tmp_path: Path) -> None:
    bg = write_music_bed_wav(tmp_path / "bg.wav", duration_s=12.0, freqs_hz=(6000.0,))
    script = write_script(
        tmp_path,
        "ogg_duck.txt",
        (
            "Episode Title: Native OGG\n\n"
            "@chapter Part One\n"
            "Alex: Speaking with native Vorbis encoding and no ffmpeg available.\n"
            "@pause 2.2s\n"
            "@chapter Part Two\n"
            "Ben: Continuing after the pause recovery window.\n"
        ),
    )
    out_ogg = tmp_path / "native.ogg"
    run_podgen(
        [
            "generate",
            str(script),
            "--provider",
            "fake",
            "--background-music",
            str(bg),
            "-o",
            str(out_ogg),
        ],
        no_ffmpeg=True,
    ).assert_ok()

    info = read_audio_file(out_ogg)
    assert abs(independent_lufs(info.samples, info.sample_rate) - (-16.0)) <= 1.2
    s_start, _ = find_active_band_bounds_s(info.samples, info.sample_rate)
    delta = estimate_ducking_delta_db(
        info.samples,
        info.sample_rate,
        speech_window=(s_start + 0.3, s_start + 1.3),
        pause_window=(s_start + 2.6, s_start + 3.6),
    )
    assert delta >= 6.0
