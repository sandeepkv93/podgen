"""
Coqui TTS provider for podcast generation.
"""
import os
import tempfile
from typing import List, Optional
from .base import TTSProvider


class CoquiProvider(TTSProvider):
    """Coqui TTS provider implementation."""
    
    def __init__(self):
        self.tts = None
        self._init_tts()
        
        # Common voice/model mappings
        self.model_map = {
            'en_us_001': 'tts_models/en/ljspeech/tacotron2-DDC',
            'en_us_002': 'tts_models/en/ljspeech/glow-tts',
            'en_us_003': 'tts_models/en/ljspeech/speedy-speech',
            'jenny': 'tts_models/en/ljspeech/neural_hmm',
            'male_01': 'tts_models/en/ljspeech/tacotron2-DDC',
            'female_01': 'tts_models/en/ljspeech/glow-tts'
        }
    
    def _init_tts(self):
        """Initialize Coqui TTS."""
        try:
            from TTS.api import TTS
            # Use a default English model
            self.tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC")
        except ImportError:
            self.tts = None
        except Exception:
            self.tts = None
    
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize text using Coqui TTS."""
        if not self.is_available():
            raise RuntimeError("Coqui TTS not available")
        
        model_name = self.model_map.get(voice_id, voice_id)
        
        # Create temporary file for output
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            # If we need to switch models
            if model_name != self.tts.model_name:
                from TTS.api import TTS
                self.tts = TTS(model_name=model_name)
            
            # Generate speech
            self.tts.tts_to_file(text=text, file_path=tmp_path)
            
            # Read the generated audio file
            with open(tmp_path, 'rb') as f:
                audio_data = f.read()
            
            return audio_data
            
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    def get_available_voices(self) -> List[str]:
        """Get available voices/models."""
        if self.is_available():
            try:
                from TTS.api import TTS
                return TTS.list_models()
            except Exception:
                pass
        
        return list(self.model_map.keys())
    
    def is_available(self) -> bool:
        """Check if Coqui TTS is available."""
        return self.tts is not None