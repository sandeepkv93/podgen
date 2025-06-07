"""
Audio normalization utilities for podcast generation.
"""
import numpy as np
from pydub import AudioSegment
from typing import List


class AudioNormalizer:
    """Audio normalization and level management."""
    
    def __init__(self, target_lufs: float = -16.0):
        self.target_lufs = target_lufs  # EBU R128 standard for podcasts
        self.target_dbfs = -20.0
        self.peak_threshold = -1.0  # dBFS
    
    def normalize_peak(self, audio: AudioSegment, target_db: float = None) -> AudioSegment:
        """Normalize audio to target peak level."""
        if target_db is None:
            target_db = self.target_dbfs
        
        # Calculate gain needed
        current_peak = audio.max_dBFS
        gain_needed = target_db - current_peak
        
        # Apply gain
        return audio.apply_gain(gain_needed)
    
    def normalize_rms(self, audio: AudioSegment, target_db: float = None) -> AudioSegment:
        """Normalize audio to target RMS level."""
        if target_db is None:
            target_db = self.target_dbfs
        
        # Calculate gain needed based on RMS
        current_rms = audio.dBFS
        gain_needed = target_db - current_rms
        
        # Apply gain
        return audio.apply_gain(gain_needed)
    
    def match_levels(self, audio_segments: List[AudioSegment]) -> List[AudioSegment]:
        """Match levels across multiple audio segments."""
        if not audio_segments:
            return []
        
        # Calculate average RMS level
        rms_levels = [segment.dBFS for segment in audio_segments]
        target_rms = sum(rms_levels) / len(rms_levels)
        
        # Normalize all segments to average level
        normalized_segments = []
        for segment in audio_segments:
            gain_needed = target_rms - segment.dBFS
            normalized_segments.append(segment.apply_gain(gain_needed))
        
        return normalized_segments
    
    def prevent_clipping(self, audio: AudioSegment) -> AudioSegment:
        """Ensure audio doesn't clip by checking peak levels."""
        if audio.max_dBFS > self.peak_threshold:
            # Reduce gain to prevent clipping
            reduction = audio.max_dBFS - self.peak_threshold
            audio = audio.apply_gain(-reduction - 0.5)  # Extra 0.5dB headroom
        
        return audio
    
    def balance_stereo(self, audio: AudioSegment) -> AudioSegment:
        """Balance stereo channels if needed."""
        if audio.channels != 2:
            return audio
        
        # Split into left and right channels
        left, right = audio.split_to_mono()
        
        # Calculate RMS for each channel
        left_rms = left.dBFS
        right_rms = right.dBFS
        
        # If there's significant imbalance, correct it
        if abs(left_rms - right_rms) > 3.0:  # 3dB threshold
            target_rms = (left_rms + right_rms) / 2
            
            left_gain = target_rms - left_rms
            right_gain = target_rms - right_rms
            
            left = left.apply_gain(left_gain)
            right = right.apply_gain(right_gain)
            
            # Recombine channels
            audio = AudioSegment.from_mono_audiosegments(left, right)
        
        return audio
    
    def apply_gentle_compression(self, audio: AudioSegment, 
                               threshold_db: float = -20.0,
                               ratio: float = 2.0) -> AudioSegment:
        """Apply gentle compression to even out levels."""
        try:
            # Simple gain reduction above threshold
            if audio.dBFS > threshold_db:
                # Calculate compression
                over_threshold = audio.dBFS - threshold_db
                reduction = over_threshold * (1 - 1/ratio)
                audio = audio.apply_gain(-reduction)
            
            return audio
        except Exception:
            # If compression fails, return original
            return audio