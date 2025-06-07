"""
TTS provider factory for podcast generation.
"""
from typing import Dict, Optional
from .base import TTSProvider
from .elevenlabs import ElevenLabsProvider
from .coqui import CoquiProvider
from .bark import BarkProvider
from .system import SystemTTSProvider


class TTSFactory:
    """Factory for creating TTS providers."""
    
    _providers: Dict[str, TTSProvider] = {}
    
    @classmethod
    def get_provider(cls, provider_name: str, **kwargs) -> TTSProvider:
        """Get a TTS provider instance."""
        if provider_name not in cls._providers:
            cls._providers[provider_name] = cls._create_provider(provider_name, **kwargs)
        
        return cls._providers[provider_name]
    
    @classmethod
    def _create_provider(cls, provider_name: str, **kwargs) -> TTSProvider:
        """Create a new provider instance."""
        provider_name = provider_name.lower()
        
        if provider_name == 'elevenlabs':
            return ElevenLabsProvider(**kwargs)
        elif provider_name == 'coqui':
            return CoquiProvider()
        elif provider_name == 'bark':
            return BarkProvider()
        elif provider_name == 'system':
            return SystemTTSProvider()
        else:
            raise ValueError(f"Unknown TTS provider: {provider_name}")
    
    @classmethod
    def get_available_providers(cls) -> Dict[str, bool]:
        """Get list of available providers and their status."""
        providers = {}
        
        try:
            elevenlabs = ElevenLabsProvider()
            providers['elevenlabs'] = elevenlabs.is_available()
        except Exception:
            providers['elevenlabs'] = False
        
        try:
            coqui = CoquiProvider()
            providers['coqui'] = coqui.is_available()
        except Exception:
            providers['coqui'] = False
        
        try:
            bark = BarkProvider()
            providers['bark'] = bark.is_available()
        except Exception:
            providers['bark'] = False
        
        try:
            system = SystemTTSProvider()
            providers['system'] = system.is_available()
        except Exception:
            providers['system'] = False
        
        return providers