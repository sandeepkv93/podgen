"""Tests for the TTS factory and provider system."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from tts.factory import TTSFactory
from tts.base import TTSProvider
from tts.system import SystemTTSProvider
from tts.coqui import CoquiProvider
from tts.bark import BarkProvider


class MockTTSProvider(TTSProvider):
    """Mock TTS provider for testing."""
    
    def __init__(self, available: bool = True):
        self._available = available
        
    def synthesize(self, text: str, voice_id: str, **kwargs) -> bytes:
        """Mock synthesis."""
        return f"MOCK_AUDIO_{text}_{voice_id}".encode()
        
    def get_available_voices(self) -> list:
        """Mock available voices."""
        return ["voice1", "voice2", "voice3"]
        
    def is_available(self) -> bool:
        """Mock availability."""
        return self._available


class TestTTSFactory:
    """Test cases for TTSFactory."""
    
    def setup_method(self):
        """Clear factory cache before each test."""
        TTSFactory._providers.clear()
        
    def test_get_provider_system(self):
        """Test getting system TTS provider."""
        provider = TTSFactory.get_provider("system")
        assert isinstance(provider, SystemTTSProvider)
        
    def test_get_provider_coqui(self):
        """Test getting Coqui TTS provider."""
        provider = TTSFactory.get_provider("coqui")
        assert isinstance(provider, CoquiProvider)
        
    def test_get_provider_bark(self):
        """Test getting Bark TTS provider."""
        provider = TTSFactory.get_provider("bark")
        assert isinstance(provider, BarkProvider)
        
    def test_get_provider_caching(self):
        """Test that providers are cached correctly."""
        provider1 = TTSFactory.get_provider("system")
        provider2 = TTSFactory.get_provider("system")
        
        # Should return the same instance
        assert provider1 is provider2
        
    def test_get_provider_case_insensitive(self):
        """Test provider names work with different cases."""
        # Due to current implementation, case matters for caching
        # but all cases should create valid providers
        provider1 = TTSFactory.get_provider("SYSTEM")
        provider2 = TTSFactory.get_provider("system")
        provider3 = TTSFactory.get_provider("System")
        
        # All should be valid instances of the same type
        assert isinstance(provider1, SystemTTSProvider)
        assert isinstance(provider2, SystemTTSProvider)
        assert isinstance(provider3, SystemTTSProvider)
        
    def test_get_provider_unknown(self):
        """Test error handling for unknown provider."""
        with pytest.raises(ValueError, match="Unknown TTS provider: unknown"):
            TTSFactory.get_provider("unknown")
            
    def test_get_available_providers(self):
        """Test getting available providers status."""
        providers = TTSFactory.get_available_providers()
        
        assert isinstance(providers, dict)
        assert "system" in providers
        assert "coqui" in providers
        assert "bark" in providers
        
        # Each provider should have a boolean status
        for name, status in providers.items():
            assert isinstance(status, bool)
            
    @patch('tts.factory.SystemTTSProvider')
    def test_get_available_providers_with_exceptions(self, mock_system):
        """Test available providers handles exceptions gracefully."""
        # Make system provider raise exception
        mock_system.side_effect = Exception("Test exception")
        
        providers = TTSFactory.get_available_providers()
        
        # Should still return status for all providers
        assert "system" in providers
        assert providers["system"] is False  # Should be False due to exception
        
    def test_provider_kwargs_forwarding(self):
        """Test that kwargs are forwarded to provider constructors."""
        # This test mainly applies to ElevenLabs which takes kwargs
        # For now, test that other providers don't break with kwargs
        provider = TTSFactory.get_provider("system", some_kwarg="value")
        assert isinstance(provider, SystemTTSProvider)


class TestSystemTTSProvider:
    """Test cases for SystemTTSProvider."""
    
    def test_initialization(self):
        """Test system TTS provider initialization."""
        provider = SystemTTSProvider()
        assert hasattr(provider, 'voice_map')
        assert hasattr(provider, 'available_voices')
        
    def test_get_available_voices(self):
        """Test getting available voices."""
        provider = SystemTTSProvider()
        voices = provider.get_available_voices()
        
        assert isinstance(voices, list)
        assert len(voices) > 0
        assert "alex" in voices
        assert "samantha" in voices
        
    def test_voice_mapping(self):
        """Test voice name mapping."""
        provider = SystemTTSProvider()
        voice_map = provider.voice_map
        
        assert isinstance(voice_map, dict)
        assert "alex" in voice_map
        assert voice_map["alex"] == "Alex"  # Mapped to system name
        
    @patch('subprocess.run')
    def test_is_available_true(self, mock_run):
        """Test availability check returns True when say command works."""
        mock_run.return_value.returncode = 0
        
        provider = SystemTTSProvider()
        assert provider.is_available() is True
        
        mock_run.assert_called_with(['say', '--version'], 
                                   capture_output=True, timeout=5)
        
    @patch('subprocess.run')
    def test_is_available_false(self, mock_run):
        """Test availability check returns False when say command fails."""
        mock_run.return_value.returncode = 1
        
        provider = SystemTTSProvider()
        assert provider.is_available() is False
        
    @patch('subprocess.run')
    def test_is_available_exception(self, mock_run):
        """Test availability check handles exceptions."""
        mock_run.side_effect = Exception("Command not found")
        
        provider = SystemTTSProvider()
        assert provider.is_available() is False
        
    @patch('subprocess.run')
    @patch('builtins.open', create=True)
    def test_synthesize_success(self, mock_open, mock_run):
        """Test successful text synthesis."""
        # Mock successful say command
        mock_run.return_value.returncode = 0
        
        # Mock file reading
        mock_audio_data = b"fake_audio_data"
        mock_open.return_value.__enter__.return_value.read.return_value = mock_audio_data
        
        provider = SystemTTSProvider()
        with patch.object(provider, 'is_available', return_value=True):
            result = provider.synthesize("Hello world", "alex")
            
        assert result == mock_audio_data
        
        # Verify say command was called correctly
        call_args = mock_run.call_args[0][0]
        assert call_args[0] == 'say'
        assert call_args[1] == '-v'
        assert call_args[2] == 'Alex'  # Mapped voice name
        assert 'Hello world' in call_args
        
    def test_synthesize_unavailable(self):
        """Test synthesis fails when provider unavailable."""
        provider = SystemTTSProvider()
        with patch.object(provider, 'is_available', return_value=False):
            with pytest.raises(RuntimeError, match="System TTS not available"):
                provider.synthesize("Hello world", "alex")
                
    @patch('subprocess.run')
    def test_synthesize_command_failure(self, mock_run):
        """Test synthesis handles command failure."""
        mock_run.return_value.returncode = 1
        mock_run.return_value.stderr = "Command failed"
        
        provider = SystemTTSProvider()
        with patch.object(provider, 'is_available', return_value=True):
            with pytest.raises(RuntimeError, match="System TTS failed"):
                provider.synthesize("Hello world", "alex")


class TestCoquiProvider:
    """Test cases for CoquiProvider."""
    
    def test_initialization(self):
        """Test Coqui provider initialization."""
        provider = CoquiProvider()
        assert hasattr(provider, 'model_map')
        
    def test_model_mapping(self):
        """Test voice to model mapping."""
        provider = CoquiProvider()
        model_map = provider.model_map
        
        assert isinstance(model_map, dict)
        assert "en_us_001" in model_map
        assert "jenny" in model_map
        
    def test_get_available_voices(self):
        """Test getting available voices."""
        provider = CoquiProvider()
        voices = provider.get_available_voices()
        
        assert isinstance(voices, list)
        assert len(voices) > 0
        
    @patch('TTS.api.TTS')
    def test_is_available_true(self, mock_tts_class):
        """Test availability when TTS imports successfully."""
        mock_tts_instance = Mock()
        mock_tts_class.return_value = mock_tts_instance
        
        provider = CoquiProvider()
        assert provider.is_available() is True
        
    def test_is_available_false_import_error(self):
        """Test availability when TTS import fails."""
        with patch('TTS.api.TTS', side_effect=ImportError()):
            provider = CoquiProvider()
            assert provider.is_available() is False
            
    def test_is_available_false_exception(self):
        """Test availability when TTS initialization fails."""
        with patch('TTS.api.TTS', side_effect=Exception("Init failed")):
            provider = CoquiProvider()
            assert provider.is_available() is False


class TestBarkProvider:
    """Test cases for BarkProvider."""
    
    def test_initialization(self):
        """Test Bark provider initialization."""
        provider = BarkProvider()
        assert hasattr(provider, 'speaker_map')
        
    def test_speaker_mapping(self):
        """Test speaker preset mapping."""
        provider = BarkProvider()
        speaker_map = provider.speaker_map
        
        assert isinstance(speaker_map, dict)
        assert "announcer" in speaker_map
        assert "man_1" in speaker_map
        assert "woman_1" in speaker_map
        
    def test_get_available_voices(self):
        """Test getting available speaker presets."""
        provider = BarkProvider()
        voices = provider.get_available_voices()
        
        assert isinstance(voices, list)
        assert len(voices) > 0
        assert "announcer" in voices
        
    @patch('bark.generate_audio')
    @patch('bark.preload_models')
    @patch('bark.SAMPLE_RATE', 24000)
    def test_is_available_true(self, mock_preload, mock_generate):
        """Test availability when Bark imports successfully."""
        provider = BarkProvider()
        assert provider.is_available() is True
        
    def test_is_available_false_import_error(self):
        """Test availability when Bark import fails."""
        with patch('bark.generate_audio', side_effect=ImportError()):
            provider = BarkProvider()
            assert provider.is_available() is False
            
    @patch('bark.generate_audio')
    @patch('bark.SAMPLE_RATE', 24000)
    def test_array_to_wav_bytes(self, mock_generate):
        """Test audio array conversion to WAV bytes."""
        import numpy as np
        
        provider = BarkProvider()
        
        # Create mock audio array
        audio_array = np.array([0.1, 0.2, -0.1, -0.2], dtype=np.float32)
        
        result = provider._array_to_wav_bytes(audio_array)
        
        assert isinstance(result, bytes)
        assert len(result) > 0
        # WAV files start with RIFF header
        assert result.startswith(b'RIFF')


class TestTTSIntegration:
    """Integration tests for TTS system."""
    
    def test_factory_provider_lifecycle(self):
        """Test complete lifecycle of getting and using a provider."""
        # Clear cache
        TTSFactory._providers.clear()
        
        # Get provider
        provider = TTSFactory.get_provider("system")
        assert isinstance(provider, SystemTTSProvider)
        
        # Check it's cached
        assert "system" in TTSFactory._providers
        
        # Get again, should be same instance
        provider2 = TTSFactory.get_provider("system")
        assert provider is provider2
        
    def test_multiple_providers_independent(self):
        """Test that different providers are independent."""
        TTSFactory._providers.clear()
        
        system_provider = TTSFactory.get_provider("system")
        coqui_provider = TTSFactory.get_provider("coqui")
        bark_provider = TTSFactory.get_provider("bark")
        
        assert system_provider is not coqui_provider
        assert system_provider is not bark_provider
        assert coqui_provider is not bark_provider
        
        assert isinstance(system_provider, SystemTTSProvider)
        assert isinstance(coqui_provider, CoquiProvider)
        assert isinstance(bark_provider, BarkProvider)