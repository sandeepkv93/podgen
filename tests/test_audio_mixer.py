"""Tests for audio mixing functionality."""
import pytest
from pathlib import Path
from pydub import AudioSegment
from audio.mixer import AudioMixer


class TestAudioMixer:
    """Test cases for AudioMixer."""
    
    def test_initialization(self):
        """Test audio mixer initialization."""
        mixer = AudioMixer()
        
        assert mixer.target_dbfs == -20.0
        assert mixer.music_volume_db == -25.0
        assert mixer.fade_duration_ms == 2000
        
    def test_load_music_file_wav(self, sample_audio_file: Path):
        """Test loading WAV music file."""
        mixer = AudioMixer()
        
        music = mixer.load_music_file(str(sample_audio_file))
        
        assert isinstance(music, AudioSegment)
        assert len(music) > 0
        
    def test_load_music_file_nonexistent(self):
        """Test loading non-existent music file."""
        mixer = AudioMixer()
        
        result = mixer.load_music_file("nonexistent_file.mp3")
        assert result is None
            
    def test_load_music_file_invalid_format(self, temp_dir: Path):
        """Test loading invalid audio format."""
        mixer = AudioMixer()
        
        # Create a text file with audio extension
        fake_audio = temp_dir / "fake_audio.mp3"
        fake_audio.write_text("This is not audio data")
        
        result = mixer.load_music_file(str(fake_audio))
        assert result is None  # Should return None on error
        
    def test_load_music_file_empty_path(self):
        """Test loading with empty path."""
        mixer = AudioMixer()
        
        result = mixer.load_music_file("")
        assert result is None
        
        result = mixer.load_music_file(None)
        assert result is None
        
    def test_prepare_background_music(self, sample_audio_segment: AudioSegment):
        """Test preparing background music."""
        mixer = AudioMixer()
        
        # Test with music shorter than duration
        target_duration = 3000
        prepared = mixer.prepare_background_music(sample_audio_segment, target_duration)
        
        assert isinstance(prepared, AudioSegment)
        assert len(prepared) == target_duration
        
    def test_prepare_background_music_longer_than_target(self, sample_audio_segment: AudioSegment):
        """Test preparing music longer than target duration."""
        mixer = AudioMixer()
        
        # Create longer music
        long_music = sample_audio_segment * 5
        target_duration = len(sample_audio_segment)
        
        prepared = mixer.prepare_background_music(long_music, target_duration)
        
        assert isinstance(prepared, AudioSegment)
        assert len(prepared) == target_duration
        
    def test_add_intro_music_with_music(self, sample_audio_segment: AudioSegment):
        """Test adding intro music to speech."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 3  # Make longer to handle crossfade
        intro_music = sample_audio_segment * 3  # Make longer to handle crossfade
        
        result = mixer.add_intro_music(speech, intro_music)
        
        assert isinstance(result, AudioSegment)
        # Result should be longer than original speech
        assert len(result) > len(speech)
        
    def test_add_intro_music_no_music(self, sample_audio_segment: AudioSegment):
        """Test adding intro music with no music."""
        mixer = AudioMixer()
        
        result = mixer.add_intro_music(sample_audio_segment, None)
        
        assert result is sample_audio_segment
        
    def test_add_outro_music_with_music(self, sample_audio_segment: AudioSegment):
        """Test adding outro music to speech."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 3  # Make longer to handle crossfade
        outro_music = sample_audio_segment * 3  # Make longer to handle crossfade
        
        result = mixer.add_outro_music(speech, outro_music)
        
        assert isinstance(result, AudioSegment)
        # Result should be longer than original speech
        assert len(result) > len(speech)
        
    def test_add_outro_music_no_music(self, sample_audio_segment: AudioSegment):
        """Test adding outro music with no music."""
        mixer = AudioMixer()
        
        result = mixer.add_outro_music(sample_audio_segment, None)
        
        assert result is sample_audio_segment
        
    def test_overlay_background_music_with_music(self, sample_audio_segment: AudioSegment):
        """Test overlaying background music on speech."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 2
        background = sample_audio_segment * 3  # Longer than speech
        
        result = mixer.overlay_background_music(speech, background)
        
        assert isinstance(result, AudioSegment)
        assert len(result) == len(speech)  # Should match speech duration
        
    def test_overlay_background_music_no_music(self, sample_audio_segment: AudioSegment):
        """Test overlay with no background music."""
        mixer = AudioMixer()
        
        result = mixer.overlay_background_music(sample_audio_segment, None)
        
        assert result is sample_audio_segment
        
    def test_master_audio(self, sample_audio_segment: AudioSegment):
        """Test audio mastering."""
        mixer = AudioMixer()
        
        mastered = mixer.master_audio(sample_audio_segment)
        
        assert isinstance(mastered, AudioSegment)
        assert len(mastered) == len(sample_audio_segment)
        
    def test_create_final_mix_speech_only(self, sample_audio_segment: AudioSegment):
        """Test creating final mix with only speech."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 2
        
        result = mixer.create_final_mix(speech)
        
        assert isinstance(result, AudioSegment)
        # Should be at least as long as speech (mastering might change length slightly)
        assert len(result) >= len(speech) - 100  # Allow for small variations
        
    def test_create_final_mix_complete(self, sample_audio_segment: AudioSegment):
        """Test complete mixing workflow."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 4  # Make longer to handle crossfades
        intro_music = sample_audio_segment * 4  # Make longer to handle crossfades
        outro_music = sample_audio_segment * 4  # Make longer to handle crossfades
        background_music = sample_audio_segment * 6
        
        result = mixer.create_final_mix(
            speech=speech,
            intro_music=intro_music,
            outro_music=outro_music,
            background_music=background_music
        )
        
        assert isinstance(result, AudioSegment)
        # Should be longer than just speech due to intro/outro
        assert len(result) > len(speech)
        
    def test_export_audio_mp3(self, sample_audio_segment: AudioSegment, temp_dir: Path):
        """Test exporting audio as MP3."""
        mixer = AudioMixer()
        
        output_file = temp_dir / "test_output.mp3"
        
        result = mixer.export_audio(sample_audio_segment, str(output_file), "mp3")
        
        assert result is True
        assert output_file.exists()
        
    def test_export_audio_wav(self, sample_audio_segment: AudioSegment, temp_dir: Path):
        """Test exporting audio as WAV."""
        mixer = AudioMixer()
        
        output_file = temp_dir / "test_output.wav"
        
        result = mixer.export_audio(sample_audio_segment, str(output_file), "wav")
        
        assert result is True
        assert output_file.exists()
        
    def test_export_audio_invalid_path(self, sample_audio_segment: AudioSegment):
        """Test exporting to invalid path."""
        mixer = AudioMixer()
        
        # Try to export to non-existent directory
        result = mixer.export_audio(sample_audio_segment, "/nonexistent/path/file.mp3", "mp3")
        
        assert result is False
        
    def test_music_file_format_support(self, temp_dir: Path, sample_audio_segment: AudioSegment):
        """Test support for different music file formats."""
        mixer = AudioMixer()
        
        # Create test files in different formats
        wav_file = temp_dir / "test.wav"
        sample_audio_segment.export(str(wav_file), format="wav")
        
        # Test WAV loading
        loaded_wav = mixer.load_music_file(str(wav_file))
        assert isinstance(loaded_wav, AudioSegment)
        
    def test_prepare_background_music_volume_adjustment(self, sample_audio_segment: AudioSegment):
        """Test that background music volume is adjusted."""
        mixer = AudioMixer()
        
        # Create audio with some content (not silent)
        from pydub.generators import Sine
        tone = Sine(440).to_audio_segment(duration=1000).apply_gain(-10)
        
        original_dbfs = tone.dBFS
        prepared = mixer.prepare_background_music(tone, len(tone))
        
        # Volume should be reduced (more negative dBFS)
        assert prepared.dBFS < original_dbfs
        
    def test_intro_music_fade_and_volume(self, sample_audio_segment: AudioSegment):
        """Test intro music has proper fade and volume."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 4  # Make longer to handle crossfade
        intro_music = sample_audio_segment * 4
        
        result = mixer.add_intro_music(speech, intro_music)
        
        assert isinstance(result, AudioSegment)
        # Should contain both intro and speech
        assert len(result) > len(speech)
        
    def test_outro_music_fade_and_volume(self, sample_audio_segment: AudioSegment):
        """Test outro music has proper fade and volume."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 4  # Make longer to handle crossfade
        outro_music = sample_audio_segment * 4
        
        result = mixer.add_outro_music(speech, outro_music)
        
        assert isinstance(result, AudioSegment)
        # Should contain both speech and outro
        assert len(result) > len(speech)
        
    def test_long_intro_music_truncation(self, sample_audio_segment: AudioSegment):
        """Test that very long intro music is truncated."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 4  # Make longer to handle crossfade
        # Create very long intro music (longer than 10 seconds)
        very_long_intro = sample_audio_segment * 20  # Much longer than 10 seconds
        
        result = mixer.add_intro_music(speech, very_long_intro)
        
        assert isinstance(result, AudioSegment)
        # Result shouldn't be extremely long due to intro truncation
        max_expected_length = len(speech) + 10000 + mixer.fade_duration_ms
        assert len(result) <= max_expected_length + 500  # Allow for crossfade effects
        
    def test_long_outro_music_truncation(self, sample_audio_segment: AudioSegment):
        """Test that very long outro music is truncated."""
        mixer = AudioMixer()
        
        speech = sample_audio_segment * 4  # Make longer to handle crossfade
        # Create very long outro music
        very_long_outro = sample_audio_segment * 20
        
        result = mixer.add_outro_music(speech, very_long_outro)
        
        assert isinstance(result, AudioSegment)
        # Result shouldn't be extremely long due to outro truncation
        max_expected_length = len(speech) + 10000 + mixer.fade_duration_ms
        assert len(result) <= max_expected_length + 500  # Allow for crossfade effects
        
    def test_background_music_looping(self, sample_audio_segment: AudioSegment):
        """Test background music looping for short music."""
        mixer = AudioMixer()
        
        short_music = sample_audio_segment[:500]  # Very short music
        target_duration = 3000  # Much longer than music
        
        prepared = mixer.prepare_background_music(short_music, target_duration)
        
        assert isinstance(prepared, AudioSegment)
        assert len(prepared) == target_duration
        
    def test_mastering_level_adjustment(self, sample_audio_segment: AudioSegment):
        """Test that mastering adjusts levels appropriately."""
        mixer = AudioMixer()
        
        # Create loud audio
        loud_audio = sample_audio_segment.apply_gain(10)
        
        mastered = mixer.master_audio(loud_audio)
        
        assert isinstance(mastered, AudioSegment)
        # Should be brought down to reasonable levels
        assert mastered.dBFS <= mixer.target_dbfs + 1.0  # Allow for some variance
        
    def test_error_recovery_in_mastering(self, sample_audio_segment: AudioSegment):
        """Test that mastering handles errors gracefully."""
        mixer = AudioMixer()
        
        # Test with normal audio (compression might fail but should continue)
        result = mixer.master_audio(sample_audio_segment)
        
        assert isinstance(result, AudioSegment)
        assert len(result) == len(sample_audio_segment)
        
    def test_workflow_integration(self, sample_audio_segment: AudioSegment):
        """Test complete workflow with all mixer features."""
        mixer = AudioMixer()
        
        # Create test components
        speech = sample_audio_segment * 4  # Make longer to handle crossfades
        intro = sample_audio_segment * 4
        outro = sample_audio_segment * 4
        background = sample_audio_segment * 6
        
        # Test step by step
        with_bg = mixer.overlay_background_music(speech, background)
        with_intro = mixer.add_intro_music(with_bg, intro)
        with_outro = mixer.add_outro_music(with_intro, outro)
        final = mixer.master_audio(with_outro)
        
        assert isinstance(final, AudioSegment)
        assert len(final) > len(speech)
        
        # Test all-in-one
        final_direct = mixer.create_final_mix(
            speech=speech,
            intro_music=intro,
            outro_music=outro,
            background_music=background
        )
        
        assert isinstance(final_direct, AudioSegment)
        # Both methods should produce similar length results
        assert abs(len(final) - len(final_direct)) < 1000  # Allow for processing differences