"""
Audio segment management for podcast generation.
"""
import io
from typing import List, Optional
from pydub import AudioSegment


class AudioSegmentManager:
    """Manages individual audio segments for podcast generation."""
    
    def __init__(self, default_pause_ms: int = 800):
        self.default_pause_ms = default_pause_ms
        self.segment_pause_ms = 2000
        self.sentence_pause_ms = 300
    
    def create_audio_segment(self, audio_bytes: bytes, format: str = "mp3") -> AudioSegment:
        """Create AudioSegment from bytes."""
        audio_io = io.BytesIO(audio_bytes)
        return AudioSegment.from_file(audio_io, format=format)
    
    def add_pause(self, duration_ms: int) -> AudioSegment:
        """Create silence segment."""
        return AudioSegment.silent(duration=duration_ms)
    
    def combine_segments(self, segments: List[AudioSegment]) -> AudioSegment:
        """Combine multiple audio segments into one."""
        if not segments:
            return AudioSegment.empty()
        
        combined = segments[0]
        for segment in segments[1:]:
            combined += segment
        
        return combined
    
    def add_speaker_transition(self, current_speaker: str, next_speaker: str) -> AudioSegment:
        """Add appropriate pause between speakers."""
        if current_speaker != next_speaker:
            return self.add_pause(self.default_pause_ms)
        else:
            return self.add_pause(self.sentence_pause_ms)
    
    def add_segment_transition(self) -> AudioSegment:
        """Add pause for segment transitions."""
        return self.add_pause(self.segment_pause_ms)
    
    def normalize_volume(self, segment: AudioSegment, target_dBFS: float = -20.0) -> AudioSegment:
        """Normalize audio volume to target level."""
        change_in_dBFS = target_dBFS - segment.dBFS
        return segment.apply_gain(change_in_dBFS)
    
    def adjust_speed(self, segment: AudioSegment, speed_factor: float) -> AudioSegment:
        """Adjust playback speed of audio segment."""
        if speed_factor == 1.0:
            return segment
        
        # Change frame rate to adjust speed
        new_frame_rate = int(segment.frame_rate * speed_factor)
        return segment._spawn(segment.raw_data, overrides={"frame_rate": new_frame_rate})
    
    def fade_in_out(self, segment: AudioSegment, fade_ms: int = 100) -> AudioSegment:
        """Add fade in and fade out to segment."""
        return segment.fade_in(fade_ms).fade_out(fade_ms)