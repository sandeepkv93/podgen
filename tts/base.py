"""
Base TTS interface for podcast generation.
"""
from abc import ABC, abstractmethod
from typing import Optional, List
import io


class TTSProvider(ABC):
    """Abstract base class for TTS providers."""
    
    @abstractmethod
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """
        Synthesize text to speech.
        
        Args:
            text: Text to synthesize
            voice_id: Voice identifier for the provider
            **kwargs: Provider-specific options
            
        Returns:
            Audio data as bytes
        """
        pass
    
    @abstractmethod
    def get_available_voices(self) -> List[str]:
        """Get list of available voice IDs."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available and configured."""
        pass