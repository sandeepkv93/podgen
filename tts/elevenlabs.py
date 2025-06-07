"""
ElevenLabs TTS provider for podcast generation.
"""
import os
from typing import List, Optional
import requests
from .base import TTSProvider


class ElevenLabsProvider(TTSProvider):
    """ElevenLabs TTS provider implementation."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('ELEVENLABS_API_KEY')
        self.base_url = "https://api.elevenlabs.io/v1"
        
        # Common voice mappings
        self.voice_map = {
            'adam': '21m00Tcm4TlvDq8ikWAM',
            'antoni': 'ErXwobaYiN019PkySvjV', 
            'arnold': 'VR6AewLTigWG4xSOukaG',
            'bella': 'EXAVITQu4vr4xnSDxMaL',
            'domi': 'AZnzlk1XvdvUeBnXmlld',
            'elli': 'MF3mGyEYCl7XYWbV9V6O',
            'josh': 'TxGEqnHWrfWFTfGW9XjX',
            'rachel': '21m00Tcm4TlvDq8ikWAM',
            'sam': 'yoZ06aMxZJJ28mfd3POQ'
        }
    
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Synthesize text using ElevenLabs API."""
        if not self.is_available():
            raise RuntimeError("ElevenLabs API key not configured")
        
        # Map common names to voice IDs
        actual_voice_id = self.voice_map.get(voice_id.lower(), voice_id)
        
        url = f"{self.base_url}/text-to-speech/{actual_voice_id}"
        
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.api_key
        }
        
        data = {
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.5,
                "style": kwargs.get('style', 0.0),
                "use_speaker_boost": True
            }
        }
        
        response = requests.post(url, json=data, headers=headers)
        
        if response.status_code != 200:
            raise RuntimeError(f"ElevenLabs API error: {response.status_code} - {response.text}")
        
        return response.content
    
    def get_available_voices(self) -> List[str]:
        """Get available voices from ElevenLabs."""
        if not self.is_available():
            return list(self.voice_map.keys())
        
        try:
            url = f"{self.base_url}/voices"
            headers = {"xi-api-key": self.api_key}
            
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                voices_data = response.json()
                return [voice['voice_id'] for voice in voices_data.get('voices', [])]
        except Exception:
            pass
        
        return list(self.voice_map.keys())
    
    def is_available(self) -> bool:
        """Check if ElevenLabs is available."""
        return bool(self.api_key)