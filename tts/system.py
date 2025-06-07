"""
System TTS provider using macOS built-in voices.
"""
import os
import tempfile
import subprocess
from typing import List
from .base import TTSProvider


class SystemTTSProvider(TTSProvider):
    """System TTS provider using built-in voices (macOS/Windows/Linux)."""
    
    def __init__(self):
        self.available_voices = self._get_system_voices()
        
        # Voice mappings for better names
        self.voice_map = {
            'alex': 'Alex',
            'samantha': 'Samantha', 
            'tom': 'Tom',
            'karen': 'Karen',
            'daniel': 'Daniel',
            'fiona': 'Fiona',
            'fred': 'Fred',
            'victoria': 'Victoria',
            'allison': 'Allison',
            'ava': 'Ava'
        }
    
    def _get_system_voices(self) -> List[str]:
        """Get available system voices."""
        try:
            if os.name == 'posix':  # macOS/Linux
                result = subprocess.run(['say', '-v', '?'], 
                                      capture_output=True, text=True)
                if result.returncode == 0:
                    voices = []
                    for line in result.stdout.split('\n'):
                        if line.strip():
                            voice_name = line.split()[0].lower()
                            voices.append(voice_name)
                    return voices[:10]  # Return first 10 voices
            return ['alex', 'samantha', 'tom', 'karen']  # Fallback
        except Exception:
            return ['alex', 'samantha', 'tom', 'karen']
    
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize text using system TTS."""
        if not self.is_available():
            raise RuntimeError("System TTS not available")
        
        # Map voice name
        system_voice = self.voice_map.get(voice_id.lower(), voice_id)
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.aiff', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            # Use macOS 'say' command
            cmd = ['say', '-v', system_voice, '-o', tmp_path, text]
            result = subprocess.run(cmd, capture_output=True)
            
            if result.returncode != 0:
                raise RuntimeError(f"System TTS failed: {result.stderr}")
            
            # Read the generated audio
            with open(tmp_path, 'rb') as f:
                audio_data = f.read()
            
            return audio_data
            
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    def get_available_voices(self) -> List[str]:
        """Get available system voices."""
        return list(self.voice_map.keys())
    
    def is_available(self) -> bool:
        """Check if system TTS is available."""
        try:
            result = subprocess.run(['say', '--version'], 
                                  capture_output=True, timeout=5)
            return result.returncode == 0
        except Exception:
            return False