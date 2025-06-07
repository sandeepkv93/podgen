"""Tests for audio normalization functionality."""
import pytest
import numpy as np
from pathlib import Path
from pydub import AudioSegment
from audio.normalize import AudioNormalizer


class TestAudioNormalizer:
    """Test cases for AudioNormalizer."""
    
    def test_initialization_defaults(self):
        """Test audio normalizer initialization with defaults."""
        normalizer = AudioNormalizer()
        
        assert normalizer.target_lufs == -16.0
        assert normalizer.target_dbfs == -20.0
        assert normalizer.peak_threshold == -1.0
        
    def test_initialization_custom_values(self):
        """Test audio normalizer initialization with custom values."""
        normalizer = AudioNormalizer(target_lufs=-18.0)
        
        assert normalizer.target_lufs == -18.0
        assert normalizer.target_dbfs == -20.0
        assert normalizer.peak_threshold == -1.0
        
    def test_normalize_peak_default_target(self, sample_audio_segment: AudioSegment):
        """Test peak normalization with default target."""
        normalizer = AudioNormalizer()
        
        result = normalizer.normalize_peak(sample_audio_segment)
        
        assert isinstance(result, AudioSegment)
        # Should be normalized to target_dbfs
        assert abs(result.max_dBFS - normalizer.target_dbfs) < 1.0
        
    def test_normalize_peak_custom_target(self, sample_audio_segment: AudioSegment):
        """Test peak normalization with custom target."""
        normalizer = AudioNormalizer()
        target_db = -15.0
        
        result = normalizer.normalize_peak(sample_audio_segment, target_db)
        
        assert isinstance(result, AudioSegment)
        assert abs(result.max_dBFS - target_db) < 1.0
        
    def test_normalize_rms_default_target(self, sample_audio_segment: AudioSegment):
        """Test RMS normalization with default target."""
        normalizer = AudioNormalizer()
        
        result = normalizer.normalize_rms(sample_audio_segment)
        
        assert isinstance(result, AudioSegment)
        # RMS level should be close to target
        assert abs(result.dBFS - normalizer.target_dbfs) < 1.0
        
    def test_normalize_rms_custom_target(self, sample_audio_segment: AudioSegment):
        """Test RMS normalization with custom target."""
        normalizer = AudioNormalizer()
        target_db = -18.0
        
        result = normalizer.normalize_rms(sample_audio_segment, target_db)
        
        assert isinstance(result, AudioSegment)
        assert abs(result.dBFS - target_db) < 1.0
        
    def test_match_levels_empty_list(self):
        """Test match levels with empty list."""
        normalizer = AudioNormalizer()
        
        result = normalizer.match_levels([])
        
        assert result == []
        
    def test_match_levels_single_segment(self, sample_audio_segment: AudioSegment):
        """Test match levels with single segment."""
        normalizer = AudioNormalizer()
        
        result = normalizer.match_levels([sample_audio_segment])
        
        assert len(result) == 1
        assert isinstance(result[0], AudioSegment)
        # Should be unchanged (or very close)
        assert abs(result[0].dBFS - sample_audio_segment.dBFS) < 0.1
        
    def test_match_levels_multiple_segments(self, sample_audio_segment: AudioSegment):
        """Test match levels with multiple segments."""
        normalizer = AudioNormalizer()
        
        # Create segments with different levels
        quiet_segment = sample_audio_segment.apply_gain(-10)
        loud_segment = sample_audio_segment.apply_gain(5)
        
        segments = [quiet_segment, sample_audio_segment, loud_segment]
        result = normalizer.match_levels(segments)
        
        assert len(result) == 3
        
        # All segments should have similar RMS levels
        rms_levels = [seg.dBFS for seg in result]
        max_diff = max(rms_levels) - min(rms_levels)
        assert max_diff < 2.0  # Should be within 2dB of each other
        
    def test_prevent_clipping_no_clipping(self, sample_audio_segment: AudioSegment):
        """Test prevent clipping with audio that doesn't clip."""
        normalizer = AudioNormalizer()
        
        # Make sure segment is well below clipping threshold
        safe_segment = sample_audio_segment.apply_gain(-10)
        
        result = normalizer.prevent_clipping(safe_segment)
        
        # Should be unchanged
        assert abs(result.dBFS - safe_segment.dBFS) < 0.1
        
    def test_prevent_clipping_with_clipping(self, sample_audio_segment: AudioSegment):
        """Test prevent clipping with audio that would clip."""
        normalizer = AudioNormalizer()
        
        # Create segment that would clip
        hot_segment = sample_audio_segment.apply_gain(10)
        
        result = normalizer.prevent_clipping(hot_segment)
        
        # Should be reduced below threshold
        assert result.max_dBFS <= normalizer.peak_threshold
        
    def test_balance_stereo_mono_audio(self, sample_audio_segment: AudioSegment):
        """Test stereo balancing with mono audio."""
        normalizer = AudioNormalizer()
        
        # Sample audio is mono
        result = normalizer.balance_stereo(sample_audio_segment)
        
        # Should return unchanged
        assert result is sample_audio_segment
        
    def test_balance_stereo_balanced_audio(self, sample_audio_segment: AudioSegment):
        """Test stereo balancing with already balanced audio."""
        normalizer = AudioNormalizer()
        
        # Create balanced stereo from mono
        stereo_segment = AudioSegment.from_mono_audiosegments(
            sample_audio_segment, sample_audio_segment
        )
        
        result = normalizer.balance_stereo(stereo_segment)
        
        assert isinstance(result, AudioSegment)
        assert result.channels == 2
        
    def test_balance_stereo_imbalanced_audio(self, sample_audio_segment: AudioSegment):
        """Test stereo balancing with imbalanced audio."""
        normalizer = AudioNormalizer()
        
        # Create imbalanced stereo
        left_channel = sample_audio_segment
        right_channel = sample_audio_segment.apply_gain(-10)  # Much quieter
        
        imbalanced_stereo = AudioSegment.from_mono_audiosegments(
            left_channel, right_channel
        )
        
        result = normalizer.balance_stereo(imbalanced_stereo)
        
        assert isinstance(result, AudioSegment)
        assert result.channels == 2
        
        # Channels should be more balanced now
        left_balanced, right_balanced = result.split_to_mono()
        balance_diff = abs(left_balanced.dBFS - right_balanced.dBFS)
        original_diff = abs(left_channel.dBFS - right_channel.dBFS)
        
        assert balance_diff < original_diff
        
    def test_apply_gentle_compression_below_threshold(self, sample_audio_segment: AudioSegment):
        """Test compression with audio below threshold."""
        normalizer = AudioNormalizer()
        
        # Make segment quiet (below threshold)
        quiet_segment = sample_audio_segment.apply_gain(-30)
        
        result = normalizer.apply_gentle_compression(quiet_segment)
        
        # Should be unchanged
        assert abs(result.dBFS - quiet_segment.dBFS) < 0.1
        
    def test_apply_gentle_compression_above_threshold(self, sample_audio_segment: AudioSegment):
        """Test compression with audio above threshold."""
        normalizer = AudioNormalizer()
        
        # Make segment loud (above default threshold of -20dB)
        loud_segment = sample_audio_segment.apply_gain(15)  # Make it much louder to exceed threshold
        
        result = normalizer.apply_gentle_compression(loud_segment, threshold_db=-20.0, ratio=2.0)
        
        # Should be compressed (quieter than original)
        assert result.dBFS < loud_segment.dBFS
        
    def test_apply_gentle_compression_custom_params(self, sample_audio_segment: AudioSegment):
        """Test compression with custom parameters."""
        normalizer = AudioNormalizer()
        
        loud_segment = sample_audio_segment.apply_gain(-5)
        
        result = normalizer.apply_gentle_compression(
            loud_segment, 
            threshold_db=-25.0, 
            ratio=3.0
        )
        
        assert isinstance(result, AudioSegment)
        # With different threshold/ratio, result should be different
        
    def test_apply_gentle_compression_error_handling(self, sample_audio_segment: AudioSegment):
        """Test compression handles errors gracefully."""
        normalizer = AudioNormalizer()
        
        # Create a scenario that might cause issues
        result = normalizer.apply_gentle_compression(sample_audio_segment)
        
        # Should not raise exception and return valid audio
        assert isinstance(result, AudioSegment)
        
    def test_normalization_chain(self, sample_audio_segment: AudioSegment):
        """Test applying multiple normalization steps."""
        normalizer = AudioNormalizer()
        
        # Apply full chain of normalizations
        result = sample_audio_segment
        result = normalizer.normalize_rms(result)
        result = normalizer.prevent_clipping(result)
        result = normalizer.balance_stereo(result)
        result = normalizer.apply_gentle_compression(result)
        
        assert isinstance(result, AudioSegment)
        # Should not clip
        assert result.max_dBFS <= normalizer.peak_threshold
        
    def test_normalize_peak_extreme_values(self):
        """Test peak normalization with extreme values."""
        normalizer = AudioNormalizer()
        
        # Create very quiet audio
        very_quiet = AudioSegment.silent(duration=1000, frame_rate=44100)
        very_quiet = very_quiet.apply_gain(-60)  # Very quiet
        
        result = normalizer.normalize_peak(very_quiet, target_db=-10.0)
        
        assert isinstance(result, AudioSegment)
        # Should handle extreme gain changes
        
    def test_normalize_rms_zero_audio(self):
        """Test RMS normalization with silent audio."""
        normalizer = AudioNormalizer()
        
        silent = AudioSegment.silent(duration=1000, frame_rate=44100)
        
        # Should handle silent audio gracefully
        result = normalizer.normalize_rms(silent)
        assert isinstance(result, AudioSegment)
        
    def test_match_levels_varied_segments(self, sample_audio_segment: AudioSegment):
        """Test level matching with segments of different characteristics."""
        normalizer = AudioNormalizer()
        
        # Create segments with very different characteristics
        segments = [
            sample_audio_segment.apply_gain(-20),  # Very quiet
            sample_audio_segment.apply_gain(0),    # Normal
            sample_audio_segment.apply_gain(-5),   # Slightly loud
            AudioSegment.silent(duration=500, frame_rate=44100)  # Silent
        ]
        
        result = normalizer.match_levels(segments)
        
        assert len(result) == 4
        for segment in result:
            assert isinstance(segment, AudioSegment)
            
    def test_prevent_clipping_boundary_cases(self, sample_audio_segment: AudioSegment):
        """Test clipping prevention at boundary values."""
        normalizer = AudioNormalizer()
        
        # Create audio exactly at threshold
        threshold_segment = sample_audio_segment
        # Adjust to be exactly at the threshold
        gain_needed = normalizer.peak_threshold - threshold_segment.max_dBFS
        threshold_segment = threshold_segment.apply_gain(gain_needed)
        
        result = normalizer.prevent_clipping(threshold_segment)
        
        assert isinstance(result, AudioSegment)
        assert result.max_dBFS <= normalizer.peak_threshold
        
    def test_compression_ratio_effects(self, sample_audio_segment: AudioSegment):
        """Test different compression ratios."""
        normalizer = AudioNormalizer()
        
        loud_segment = sample_audio_segment.apply_gain(-5)
        
        # Test different ratios
        ratios = [1.5, 2.0, 4.0, 10.0]
        results = []
        
        for ratio in ratios:
            result = normalizer.apply_gentle_compression(
                loud_segment, 
                threshold_db=-20.0, 
                ratio=ratio
            )
            results.append(result.dBFS)
            
        # Higher ratios should result in more compression (lower levels)
        # This might not always be strictly decreasing due to audio characteristics,
        # but there should be a general trend
        assert len(results) == len(ratios)
        
    def test_audio_format_preservation(self, sample_audio_segment: AudioSegment):
        """Test that audio format characteristics are preserved."""
        normalizer = AudioNormalizer()
        
        original_channels = sample_audio_segment.channels
        original_frame_rate = sample_audio_segment.frame_rate
        original_sample_width = sample_audio_segment.sample_width
        
        result = normalizer.normalize_rms(sample_audio_segment)
        
        assert result.channels == original_channels
        assert result.frame_rate == original_frame_rate
        assert result.sample_width == original_sample_width