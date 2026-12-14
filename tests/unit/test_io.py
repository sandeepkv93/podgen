"""Unit tests for src/podgen/audio/io.py (both native soundfile and live ffmpeg/ffprobe)."""

from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from podgen.audio.buffer import AudioBuffer
from podgen.audio.io import _iso639_2_language, export_audio, load_audio
from podgen.exceptions import AudioExportError, AudioProcessingError, MissingDependencyError
from podgen.models import ChapterMarker, EpisodeMetadata


def _sine_buf(
    *,
    duration_s: float = 1.5,
    freq_hz: float = 440.0,
    sample_rate: int = 24000,
    channels: int = 1,
    amplitude: float = 0.25,
) -> AudioBuffer:
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if channels == 1:
        return AudioBuffer(samples=mono, sample_rate=sample_rate)
    return AudioBuffer(samples=np.tile(mono[:, np.newaxis], (1, channels)), sample_rate=sample_rate)


def _ffprobe_inspect(path: Path) -> dict[str, object]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_chapters",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return dict(json.loads(res.stdout))


class TestLoadAudioNativeAndEdgeCases:
    def test_load_wav_with_resample_and_mono_downmix(self, tmp_path: Path) -> None:
        src = _sine_buf(duration_s=0.5, sample_rate=44100, channels=2, amplitude=0.3)
        wav_path = tmp_path / "stereo_44k.wav"
        export_audio(src, wav_path)

        loaded = load_audio(wav_path, target_sr=24000, mono=True)
        assert loaded.sample_rate == 24000
        assert loaded.num_channels == 1
        assert abs(loaded.duration_s - 0.5) <= 0.01
        assert abs(loaded.rms_dbfs - src.rms_dbfs) <= 0.5

    def test_load_zero_frame_and_multichannel_wav(self, tmp_path: Path) -> None:
        empty_wav = tmp_path / "empty.wav"
        sf.write(str(empty_wav), np.zeros((0, 1), dtype=np.float32), 24000, subtype="PCM_16")
        empty_buf = load_audio(empty_wav)
        assert empty_buf.num_frames == 0
        assert empty_buf.is_silent is True

        quad_wav = tmp_path / "quad.wav"
        quad_data = np.full((1200, 4), 0.25, dtype=np.float32)
        sf.write(str(quad_wav), quad_data, 24000, subtype="PCM_16")
        down = load_audio(quad_wav)
        assert down.num_channels == 1
        assert down.num_frames == 1200
        assert math.isclose(float(down.samples[100, 0]), 0.25, abs_tol=1e-3)

    def test_missing_file_and_bad_args(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_audio(tmp_path / "missing.wav")
        with pytest.raises(AudioProcessingError):
            load_audio(tmp_path / "bad.wav", target_sr=True)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            load_audio("", mono=False)


class TestExportAudioNoFFmpeg:
    def test_native_wav_flac_ogg_with_tags_and_path_rules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", "")
        assert shutil.which("ffmpeg") is None

        buf = _sine_buf(duration_s=0.6, sample_rate=24000, channels=2, amplitude=0.25)
        meta = EpisodeMetadata(
            title="Test Episode",
            show="PodGen Show",
            author="Jane Host",
            description="Test description",
            date="2026-12-12",
        )

        # Dot in parent directory + nested missing parent directories.
        for ext in ("wav", "flac", "ogg"):
            out_path = tmp_path / "v1.0" / "nested" / f"episode.{ext}"
            returned = export_audio(buf, out_path, metadata=meta)
            assert returned == out_path
            assert out_path.is_file()

            with sf.SoundFile(str(out_path)) as sf_obj:
                assert sf_obj.samplerate == 24000
                assert sf_obj.channels == 2
                assert sf_obj.title == "Test Episode"
                assert sf_obj.artist == "Jane Host"
                assert sf_obj.album == "PodGen Show"

            reloaded = load_audio(out_path)
            assert abs(reloaded.rms_dbfs - buf.rms_dbfs) <= 0.5

    def test_native_opus_resamples_44100_to_48000_without_ffmpeg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", "")
        buf_44k = _sine_buf(duration_s=0.6, sample_rate=44100, channels=1, amplitude=0.25)
        opus_path = tmp_path / "native.opus"
        export_audio(buf_44k, opus_path)
        assert opus_path.is_file()
        reloaded = load_audio(opus_path)
        assert reloaded.sample_rate == 48000

    def test_m4a_without_ffmpeg_raises_actionable_missing_dependency(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", "")
        buf = _sine_buf(duration_s=0.4)
        with pytest.raises(MissingDependencyError, match="ffmpeg"):
            export_audio(buf, tmp_path / "out.m4a")

        fake_m4a = tmp_path / "fake.m4a"
        fake_m4a.write_bytes(b"not-real-m4a")
        with pytest.raises(MissingDependencyError, match="ffmpeg"):
            load_audio(fake_m4a)

    def test_extensionless_and_unsupported_format_errors(self, tmp_path: Path) -> None:
        buf = _sine_buf(duration_s=0.2)
        with pytest.raises(AudioExportError):
            export_audio(buf, tmp_path / "no_extension")
        with pytest.raises(AudioExportError):
            export_audio(buf, tmp_path / "episode.aac")

    def test_soundfile_export_sanitizes_nul_and_crlf_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", "")
        buf = _sine_buf(duration_s=0.4, sample_rate=24000, channels=1)
        out_flac = tmp_path / "sanitized.flac"
        export_audio(
            buf,
            out_flac,
            metadata=EpisodeMetadata(
                title="Line1\r\nLine2\x00",
                author="Host\x00Name",
            ),
        )
        with sf.SoundFile(str(out_flac)) as sf_obj:
            assert sf_obj.title == "Line1\nLine2"
            assert sf_obj.artist == "HostName"


class TestIso6392Language:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("en", "eng"),
            ("en-US", "eng"),
            ("en_US", "eng"),
            ("en_GB.UTF-8", "eng"),
            ("es", "spa"),
            ("es-419", "spa"),
            ("zh", "zho"),
            ("zh-Hans-CN", "zho"),
            ("fr", "fra"),
            ("de", "deu"),
            ("ja", "jpn"),
            ("ko", "kor"),
            ("pt", "por"),
            ("hi", "hin"),
            ("ar", "ara"),
            ("ru", "rus"),
            ("it", "ita"),
            ("nl", "nld"),
            ("pl", "pol"),
            ("sv", "swe"),
            ("tr", "tur"),
            ("vi", "vie"),
            ("uk", "ukr"),
            ("id", "ind"),
            ("English", "eng"),
            ("Spanish", "spa"),
            ("fra", "fra"),
            ("ENG", "eng"),
            ("deu-AT", "deu"),
            ("", None),
            ("   ", None),
            ("123", None),
            ("en1", None),
            ("x", None),
            ("xx", None),
            ("invalid-language", None),
        ],
    )
    def test_iso639_2_language_normalization(self, raw: str, expected: str | None) -> None:
        assert _iso639_2_language(raw) == expected

    def test_export_audio_m4a_passes_stream_language_flag_to_ffmpeg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_cmds: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd: list[str]) -> None:
                captured_cmds.append(cmd)
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO(b"")
                self.returncode = 0
                Path(cmd[-1]).write_bytes(b"fake-m4a")

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def kill(self) -> None:
                pass

        monkeypatch.setattr(
            shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
        )
        monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kwargs: _FakeProc(cmd))

        buf = _sine_buf(duration_s=0.1)
        export_audio(buf, tmp_path / "en_us.m4a", metadata=EpisodeMetadata(language="en-US"))
        export_audio(buf, tmp_path / "bad.m4a", metadata=EpisodeMetadata(language="invalid"))
        export_audio(buf, tmp_path / "track.mp3", metadata=EpisodeMetadata(language="en"))

        assert len(captured_cmds) == 3
        cmd_en_us, cmd_bad, cmd_mp3 = captured_cmds
        idx = cmd_en_us.index("-metadata:s:a:0")
        assert cmd_en_us[idx + 1] == "language=eng"
        assert "-metadata:s:a:0" not in cmd_bad
        assert "-metadata:s:a:0" not in cmd_mp3

    def test_export_audio_strips_nul_bytes_and_skips_ffmetadata_file_for_vorbis(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_cmds: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd: list[str]) -> None:
                captured_cmds.append(cmd)
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO(b"")
                self.returncode = 0
                Path(cmd[-1]).write_bytes(b"fake-out")

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def kill(self) -> None:
                pass

        monkeypatch.setattr(
            shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
        )
        monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kwargs: _FakeProc(cmd))

        buf = _sine_buf(duration_s=0.2)
        meta = EpisodeMetadata(title="Meta\x00Title\\", author="Host\\")
        chapters = (ChapterMarker(index=0, title="Ch\x001\\", start_s=0.0, end_s=0.2),)
        export_audio(buf, tmp_path / "out.opus", metadata=meta, chapters=chapters)
        export_audio(buf, tmp_path / "out.mp3", metadata=meta, chapters=chapters)

        cmd_opus, cmd_mp3 = captured_cmds
        assert "-map_chapters" not in cmd_opus
        assert "-map_metadata" not in cmd_opus
        assert "title=MetaTitle\\" in cmd_opus
        assert "artist=Host\\" in cmd_opus
        assert "CHAPTER001NAME=Ch1\\" in cmd_opus
        assert "-map_chapters" in cmd_mp3
        assert "-map_metadata" not in cmd_mp3
        assert "-metadata:c:0" in cmd_mp3
        assert "title=Ch1\\" in cmd_mp3


@pytest.mark.ffmpeg
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not on PATH")
class TestLiveFFmpegExportAndProbe:
    @pytest.mark.parametrize("ext", ["mp3", "m4a", "opus", "flac", "ogg"])
    def test_export_all_5_formats_with_chapters_and_escaped_metadata(
        self, tmp_path: Path, ext: str
    ) -> None:
        buf = _sine_buf(
            duration_s=2.0, freq_hz=440.0, sample_rate=44100, channels=2, amplitude=0.25
        )
        meta = EpisodeMetadata(
            title=r"Ep 1 = ; # \ Live",
            show="Show #1",
            author="Jane=Host",
            description="Line 1\nLine 2",
            language="en",
            date="2026-12-12",
        )
        chapters = (
            ChapterMarker(index=0, title="Opening = #1", start_s=0.0, end_s=1.0),
            ChapterMarker(index=1, title="Main; Topic", start_s=1.0, end_s=2.0),
        )
        out_path = tmp_path / f"episode.{ext}"
        export_audio(buf, out_path, metadata=meta, chapters=chapters)
        assert out_path.is_file()

        # Verify no leftover temp files.
        leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".tmp_")]
        assert leftovers == []

        probe = _ffprobe_inspect(out_path)
        probe_chapters = probe.get("chapters")
        assert isinstance(probe_chapters, list)
        assert len(probe_chapters) == 2

        for exp, got in zip(chapters, probe_chapters, strict=True):
            assert got["tags"]["title"] == exp.title
            assert abs(float(got["start_time"]) - exp.start_s) <= 0.05
            if ext not in ("opus", "ogg"):
                assert abs(float(got["end_time"]) - exp.end_s) <= 0.05

        fmt_tags = (probe.get("format") or {}).get("tags")  # type: ignore[union-attr]
        stream_tags = probe["streams"][0].get("tags")  # type: ignore[index]
        tags = fmt_tags if (isinstance(fmt_tags, dict) and "title" in fmt_tags) else stream_tags
        assert isinstance(tags, dict)
        assert tags.get("title") == r"Ep 1 = ; # \ Live"
        assert tags.get("artist") == "Jane=Host"
        assert tags.get("album") == "Show #1"

        # Round-trip decode via load_audio (including M4A via ffmpeg!).
        decoded = load_audio(out_path, target_sr=44100)
        assert decoded.num_channels == 2
        assert abs(decoded.rms_dbfs - buf.rms_dbfs) <= 1.0

    def test_zero_ms_chapter_and_ffprobe_absent_decode_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        buf = _sine_buf(duration_s=1.0, sample_rate=24000, channels=1, amplitude=0.25)
        chapters = (
            ChapterMarker(index=1, title="Empty", start_s=0.0, end_s=0.0),
            ChapterMarker(index=2, title="Body", start_s=0.0, end_s=1.0),
        )
        m4a_path = tmp_path / "zero_ch.m4a"
        export_audio(buf, m4a_path, chapters=chapters)
        probe = _ffprobe_inspect(m4a_path)
        assert len(probe["chapters"]) == 2  # type: ignore[arg-type]

        # Test temp WAV decode fallback when ffprobe is unavailable.
        orig_which = shutil.which

        def _which_no_ffprobe(cmd: str, *args: object, **kwargs: object) -> str | None:
            if cmd == "ffprobe":
                return None
            return orig_which(cmd)

        monkeypatch.setattr(shutil, "which", _which_no_ffprobe)
        decoded = load_audio(m4a_path)
        assert decoded.sample_rate == 24000
        assert abs(decoded.duration_s - 1.0) <= 0.1

    def test_ffmpeg_nonzero_exit_cleans_temp_and_raises_export_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        buf = _sine_buf(duration_s=0.5, sample_rate=24000, channels=1)
        out_path = tmp_path / "fail.m4a"
        monkeypatch.setattr(
            "podgen.audio.io._codec_args_for_format",
            lambda _fmt: ["-c:a", "nonexistent_codec_xyz"],
        )
        with pytest.raises(AudioExportError, match="ffmpeg failed"):
            export_audio(buf, out_path)

        assert not out_path.exists()
        leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".tmp_")]
        assert leftovers == []

    @pytest.mark.parametrize("ext", ["opus", "ogg", "flac", "mp3", "m4a"])
    def test_fractional_chapter_timestamps_no_rounding_shift(
        self, tmp_path: Path, ext: str
    ) -> None:
        """Regression test for ffmpeg 6.x oggenc +1.000s shift on >=0.500s fractional chapters."""
        buf = _sine_buf(duration_s=5.0, freq_hz=440.0, sample_rate=48000, channels=2)
        meta = EpisodeMetadata(
            title="Ep #1: Fractional Chapters",
            show="PodGen",
            author="Host",
            description="Testing fractional chapter timestamps",
            language="en",
            date="2026-12-12",
        )
        chapters = (
            ChapterMarker(index=0, title="Ch 1 = Intro", start_s=0.0, end_s=1.5),
            ChapterMarker(index=1, title="Ch 2; Deep Dive", start_s=1.5, end_s=3.75),
            ChapterMarker(index=2, title="Ch 3 # Outro", start_s=3.75, end_s=5.0),
        )
        out_path = tmp_path / f"fractional.{ext}"
        export_audio(buf, out_path, metadata=meta, chapters=chapters)

        probe = _ffprobe_inspect(out_path)
        probe_chapters = probe.get("chapters")
        assert isinstance(probe_chapters, list)
        assert len(probe_chapters) == 3

        for exp, got in zip(chapters, probe_chapters, strict=True):
            assert got["tags"]["title"] == exp.title
            assert abs(float(got["start_time"]) - exp.start_s) <= 0.05
            assert abs(float(got["end_time"]) - exp.end_s) <= 0.05

        fmt_tags = (probe.get("format") or {}).get("tags")  # type: ignore[union-attr]
        stream_tags = probe["streams"][0].get("tags")  # type: ignore[index]
        tags = fmt_tags if (isinstance(fmt_tags, dict) and "title" in fmt_tags) else stream_tags
        assert isinstance(tags, dict)
        assert tags.get("title") == "Ep #1: Fractional Chapters"
        assert tags.get("artist") == "Host"
        assert tags.get("album") == "PodGen"

    @pytest.mark.parametrize(
        ("lang", "expected_iso3"),
        [
            ("en", "eng"),
            ("es", "spa"),
            ("en-US", "eng"),
            ("zh", "zho"),
            ("fra", "fra"),
        ],
    )
    def test_m4a_preserves_stream_language_tag(
        self, tmp_path: Path, lang: str, expected_iso3: str
    ) -> None:
        buf = _sine_buf(duration_s=0.5, sample_rate=44100, channels=1, amplitude=0.25)
        out_path = tmp_path / f"lang_{lang}.m4a"
        export_audio(buf, out_path, metadata=EpisodeMetadata(title="Lang Test", language=lang))

        probe = _ffprobe_inspect(out_path)
        streams = probe.get("streams")
        assert isinstance(streams, list) and streams
        stream_tags = streams[0].get("tags")
        assert isinstance(stream_tags, dict)
        assert stream_tags.get("language") == expected_iso3

    @pytest.mark.parametrize("ext", ["mp3", "m4a", "opus", "ogg", "flac"])
    def test_trailing_backslash_metadata_no_swallowing_all_5_formats(
        self, tmp_path: Path, ext: str
    ) -> None:
        """Regression test for FFmpeg 6.1.1 ffmetadec trailing-backslash tag swallowing."""
        buf = _sine_buf(duration_s=1.0, sample_rate=44100, channels=2, amplitude=0.25)
        meta = EpisodeMetadata(
            title="MetaTitle\\",
            author="MetaAuthor\\",
            show="MetaShow\\",
            description="MetaDesc = ; # \\ \nLine2\\",
            language="en",
            date="2026-12-12",
        )
        chapters = (ChapterMarker(index=0, title="Intro", start_s=0.0, end_s=1.0),)
        out_path = tmp_path / f"trailing_meta.{ext}"
        export_audio(buf, out_path, metadata=meta, chapters=chapters)

        probe = _ffprobe_inspect(out_path)
        fmt_tags = (probe.get("format") or {}).get("tags")  # type: ignore[union-attr]
        stream_tags = probe["streams"][0].get("tags")  # type: ignore[index]
        tags = fmt_tags if (isinstance(fmt_tags, dict) and "title" in fmt_tags) else stream_tags
        assert isinstance(tags, dict)
        assert tags.get("title") == "MetaTitle\\"
        assert tags.get("artist") == "MetaAuthor\\"
        assert tags.get("album") == "MetaShow\\"
        assert tags.get("comment") == "MetaDesc = ; # \\ \nLine2\\"
        assert tags.get("date") == "2026-12-12"
        if ext == "m4a":
            assert isinstance(stream_tags, dict)
            assert stream_tags.get("language") == "eng"
        else:
            assert tags.get("language") == "en"

    @pytest.mark.parametrize("ext", ["opus", "ogg", "flac", "mp3", "m4a"])
    def test_trailing_backslash_chapters_preserved_without_corruption(
        self, tmp_path: Path, ext: str
    ) -> None:
        """Regression test for trailing backslashes in Vorbis/ID3/MP4 chapter titles."""
        buf = _sine_buf(duration_s=3.0, sample_rate=48000, channels=2, amplitude=0.25)
        meta = EpisodeMetadata(title="Ep\\", author="Host\\", show="Show\\")
        chapters = (
            ChapterMarker(index=0, title="EndsWithBackslash\\", start_s=0.0, end_s=0.5),
            ChapterMarker(index=1, title="DoubleBackslash\\\\", start_s=0.5, end_s=1.5),
            ChapterMarker(index=2, title="Next = ; # \\ Chapter", start_s=1.5, end_s=3.0),
        )
        out_path = tmp_path / f"trailing_chapters.{ext}"
        export_audio(buf, out_path, metadata=meta, chapters=chapters)

        probe = _ffprobe_inspect(out_path)
        probe_chapters = probe.get("chapters")
        assert isinstance(probe_chapters, list)
        assert len(probe_chapters) == 3

        for exp, got in zip(chapters, probe_chapters, strict=True):
            assert got["tags"]["title"] == exp.title
            assert abs(float(got["start_time"]) - exp.start_s) <= 0.05
            if ext != "opus":
                assert abs(float(got["end_time"]) - exp.end_s) <= 0.05
