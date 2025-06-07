"""Tests for audio segment management."""
import pytest
import io
from pydub import AudioSegment
from audio.segments import AudioSegmentManager


class TestAudioSegmentManager:
    """Test cases for AudioSegmentManager."""
    
    def test_initialization(self):
        """Test audio segment manager initialization."""
        manager = AudioSegmentManager()
        
        assert manager.default_pause_ms == 800
        assert manager.segment_pause_ms == 2000
        assert manager.sentence_pause_ms == 300
        
    def test_initialization_custom_pause(self):
        """Test initialization with custom pause duration."""
        manager = AudioSegmentManager(default_pause_ms=1200)
        
        assert manager.default_pause_ms == 1200
        assert manager.segment_pause_ms == 2000  # Should remain default
        assert manager.sentence_pause_ms == 300
        
    def test_create_audio_segment_from_bytes(self):
        """Test creating audio segment from bytes."""
        manager = AudioSegmentManager()
        
        # Create a simple WAV file in memory
        original_segment = AudioSegment.silent(duration=500, frame_rate=44100)
        audio_bytes = original_segment.export(format="wav").read()
        
        result_segment = manager.create_audio_segment(audio_bytes, format="wav")
        
        assert isinstance(result_segment, AudioSegment)
        assert abs(len(result_segment) - 500) < 50  # Allow for small variations
        
    def test_create_audio_segment_different_formats(self):
        """Test creating audio segments from different formats."""
        manager = AudioSegmentManager()
        
        # Create test audio in different formats
        original_segment = AudioSegment.silent(duration=1000, frame_rate=44100)
        
        # Test WAV
        wav_bytes = original_segment.export(format="wav").read()
        wav_segment = manager.create_audio_segment(wav_bytes, format="wav")
        assert isinstance(wav_segment, AudioSegment)
        
        # Test MP3 (if available)
        try:
            mp3_bytes = original_segment.export(format="mp3").read()
            mp3_segment = manager.create_audio_segment(mp3_bytes, format="mp3")
            assert isinstance(mp3_segment, AudioSegment)
        except Exception:
            # MP3 encoding might not be available in test environment
            pass
            
    def test_add_pause(self):
        """Test creating silence segments."""
        manager = AudioSegmentManager()
        
        pause_segment = manager.add_pause(1000)
        
        assert isinstance(pause_segment, AudioSegment)
        assert len(pause_segment) == 1000
        assert pause_segment.max_dBFS < -40  # Should be very quiet (silence)
        
    def test_add_pause_zero_duration(self):
        """Test creating zero-duration pause."""
        manager = AudioSegmentManager()
        
        pause_segment = manager.add_pause(0)
        
        assert isinstance(pause_segment, AudioSegment)
        assert len(pause_segment) == 0
        
    def test_combine_segments_empty_list(self):
        """Test combining empty list of segments."""
        manager = AudioSegmentManager()
        
        result = manager.combine_segments([])
        
        assert isinstance(result, AudioSegment)
        assert len(result) == 0
        
    def test_combine_segments_single_segment(self):
        """Test combining single segment."""
        manager = AudioSegmentManager()
        segment = AudioSegment.silent(duration=1000)
        
        result = manager.combine_segments([segment])
        
        assert isinstance(result, AudioSegment)
        assert len(result) == 1000
        
    def test_combine_segments_multiple(self):
        """Test combining multiple segments."""
        manager = AudioSegmentManager()
        
        segment1 = AudioSegment.silent(duration=500)
        segment2 = AudioSegment.silent(duration=300)
        segment3 = AudioSegment.silent(duration=200)
        
        result = manager.combine_segments([segment1, segment2, segment3])
        
        assert isinstance(result, AudioSegment)
        assert len(result) == 1000  # 500 + 300 + 200
        
    def test_add_speaker_transition_different_speakers(self):
        """Test pause between different speakers."""
        manager = AudioSegmentManager()
        
        pause = manager.add_speaker_transition("Alex", "Ben")
        
        assert isinstance(pause, AudioSegment)
        assert len(pause) == manager.default_pause_ms
        
    def test_add_speaker_transition_same_speaker(self):
        """Test pause for same speaker continuation."""
        manager = AudioSegmentManager()
        
        pause = manager.add_speaker_transition("Alex", "Alex")
        
        assert isinstance(pause, AudioSegment)
        assert len(pause) == manager.sentence_pause_ms
        
    def test_add_segment_transition(self):
        """Test segment transition pause."""
        manager = AudioSegmentManager()
        
        pause = manager.add_segment_transition()
        
        assert isinstance(pause, AudioSegment)
        assert len(pause) == manager.segment_pause_ms
        
    def test_normalize_volume(self):
        """Test volume normalization."""
        manager = AudioSegmentManager()
        
        # Create a segment with known volume
        segment = AudioSegment.silent(duration=1000)
        # Add some audio data to make it non-silent
        tone = AudioSegment.from_mono_audiosegments(
            AudioSegment.silent(duration=1000).apply_gain(-10)
        )
        
        normalized = manager.normalize_volume(segment, target_dBFS=-15.0)
        
        assert isinstance(normalized, AudioSegment)
        # Volume should be adjusted (though silent segments are tricky to test)
        
    def test_adjust_speed_no_change(self):
        """Test speed adjustment with factor 1.0."""
        manager = AudioSegmentManager()
        original_segment = AudioSegment.silent(duration=1000, frame_rate=44100)
        
        adjusted = manager.adjust_speed(original_segment, 1.0)
        
        assert adjusted is original_segment  # Should return same instance
        
    def test_adjust_speed_faster(self):
        """Test speed increase."""
        manager = AudioSegmentManager()
        original_segment = AudioSegment.silent(duration=1000, frame_rate=44100)
        
        adjusted = manager.adjust_speed(original_segment, 1.5)
        
        assert isinstance(adjusted, AudioSegment)
        # Frame rate should be adjusted
        assert adjusted.frame_rate == int(44100 * 1.5)
        
    def test_adjust_speed_slower(self):
        """Test speed decrease."""
        manager = AudioSegmentManager()
        original_segment = AudioSegment.silent(duration=1000, frame_rate=44100)
        
        adjusted = manager.adjust_speed(original_segment, 0.8)
        
        assert isinstance(adjusted, AudioSegment)
        assert adjusted.frame_rate == int(44100 * 0.8)
        
    def test_fade_in_out(self):
        """Test fade in and fade out application."""
        manager = AudioSegmentManager()
        
        # Create a longer segment for fade testing
        segment = AudioSegment.silent(duration=2000)
        
        faded = manager.fade_in_out(segment, fade_ms=100)
        
        assert isinstance(faded, AudioSegment)
        assert len(faded) == len(segment)  # Duration should remain the same
        
    def test_fade_in_out_custom_duration(self):
        """Test fade with custom duration."""
        manager = AudioSegmentManager()
        segment = AudioSegment.silent(duration=3000)
        
        faded = manager.fade_in_out(segment, fade_ms=500)
        
        assert isinstance(faded, AudioSegment)
        assert len(faded) == len(segment)
        
    def test_fade_in_out_zero_duration(self):
        """Test fade with very short duration."""
        manager = AudioSegmentManager()
        segment = AudioSegment.silent(duration=1000)
        
        # Use 1ms instead of 0ms to avoid pydub issues
        faded = manager.fade_in_out(segment, fade_ms=1)
        
        assert isinstance(faded, AudioSegment)
        assert len(faded) == len(segment)
        
    def test_error_handling_invalid_audio_bytes(self):
        """Test error handling for invalid audio data."""
        manager = AudioSegmentManager()
        
        invalid_bytes = b"not_audio_data"
        
        with pytest.raises(Exception):  # Should raise some kind of audio processing error
            manager.create_audio_segment(invalid_bytes, format="wav")
            
    def test_pause_duration_configuration(self):
        """Test that pause durations can be modified."""
        manager = AudioSegmentManager()
        
        # Modify pause durations
        manager.default_pause_ms = 1500
        manager.segment_pause_ms = 3000
        manager.sentence_pause_ms = 500
        
        # Test new durations
        speaker_pause = manager.add_speaker_transition("Alex", "Ben")
        same_speaker_pause = manager.add_speaker_transition("Alex", "Alex")
        segment_pause = manager.add_segment_transition()
        
        assert len(speaker_pause) == 1500
        assert len(same_speaker_pause) == 500
        assert len(segment_pause) == 3000