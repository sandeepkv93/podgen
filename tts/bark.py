"""
Bark TTS provider for podcast generation.
"""
import os
import tempfile
import numpy as np
from typing import List, Optional
from .base import TTSProvider


class BarkProvider(TTSProvider):
    """Bark TTS provider implementation."""
    
    def __init__(self):
        self.bark = None
        self._init_bark()
        
        # Common speaker presets
        self.speaker_map = {
            'announcer': 'v2/en_speaker_6',
            'storyteller': 'v2/en_speaker_9', 
            'person_a': 'v2/en_speaker_0',
            'person_b': 'v2/en_speaker_1',
            'woman_1': 'v2/en_speaker_2',
            'woman_2': 'v2/en_speaker_3',
            'man_1': 'v2/en_speaker_4',
            'man_2': 'v2/en_speaker_5',
            'old_man': 'v2/en_speaker_7',
            'young_woman': 'v2/en_speaker_8'
        }
    
    def _init_bark(self):
        """Initialize Bark TTS."""
        try:
            from bark import SAMPLE_RATE, generate_audio, preload_models
            self.bark = generate_audio
            self.sample_rate = SAMPLE_RATE
            # Preload models for faster generation
            preload_models()
        except ImportError:
            self.bark = None
        except Exception:
            self.bark = None
    
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize text using Bark."""
        if not self.is_available():
            raise RuntimeError("Bark TTS not available")
        
        # Map speaker name to preset
        speaker_preset = self.speaker_map.get(voice_id, voice_id)
        
        # Generate audio
        audio_array = self.bark(text, history_prompt=speaker_preset)
        
        # Convert to WAV format
        return self._array_to_wav_bytes(audio_array)
    
    def _array_to_wav_bytes(self, audio_array: np.ndarray) -> bytes:
        """Convert numpy array to WAV bytes."""
        import wave
        import io
        
        # Normalize audio to 16-bit range
        audio_normalized = np.int16(audio_array / np.max(np.abs(audio_array)) * 32767)
        
        # Create WAV file in memory
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_normalized.tobytes())
        
        wav_buffer.seek(0)
        return wav_buffer.read()
    
    def get_available_voices(self) -> List[str]:
        """Get available speaker presets."""
        return list(self.speaker_map.keys())
    
    def is_available(self) -> bool:
        """Check if Bark TTS is available."""
        return self.bark is not None