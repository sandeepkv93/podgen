"""Tests for ElevenLabs TTS provider."""
import pytest
from unittest.mock import Mock, patch, MagicMock
import requests
from tts.elevenlabs import ElevenLabsProvider


class TestElevenLabsProvider:
    """Test cases for ElevenLabsProvider."""
    
    def test_initialization_with_api_key(self):
        """Test initialization with provided API key."""
        provider = ElevenLabsProvider(api_key="test_key_123")
        assert provider.api_key == "test_key_123"
        assert provider.base_url == "https://api.elevenlabs.io/v1"
        
    def test_initialization_with_env_var(self, mock_env_vars):
        """Test initialization with environment variable."""
        provider = ElevenLabsProvider()
        assert provider.api_key == "test_api_key_12345"
        
    def test_initialization_no_key(self):
        """Test initialization without API key."""
        with patch.dict('os.environ', {}, clear=True):
            provider = ElevenLabsProvider()
            assert provider.api_key is None
            
    def test_voice_mapping(self):
        """Test voice mapping dictionary."""
        provider = ElevenLabsProvider(api_key="test")
        
        assert isinstance(provider.voice_map, dict)
        assert "adam" in provider.voice_map
        assert "rachel" in provider.voice_map
        assert "sam" in provider.voice_map
        
        # Check voice IDs are proper format
        for voice_name, voice_id in provider.voice_map.items():
            assert isinstance(voice_name, str)
            assert isinstance(voice_id, str)
            assert len(voice_id) > 10  # ElevenLabs IDs are long strings
            
    def test_is_available_true(self):
        """Test availability when API key is present."""
        provider = ElevenLabsProvider(api_key="test_key")
        assert provider.is_available() is True
        
    def test_is_available_false(self):
        """Test availability when API key is missing."""
        provider = ElevenLabsProvider(api_key=None)
        assert provider.is_available() is False
        
        provider = ElevenLabsProvider(api_key="")
        assert provider.is_available() is False
        
    @patch('tts.elevenlabs.requests.post')
    def test_synthesize_success(self, mock_post):
        """Test successful text synthesis."""
        # Mock successful API response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_audio_data"
        mock_post.return_value = mock_response
        
        provider = ElevenLabsProvider(api_key="test_key")
        result = provider.synthesize("Hello world", "adam")
        
        assert result == b"fake_audio_data"
        
        # Verify API call
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        
        # Check URL
        expected_voice_id = provider.voice_map["adam"]
        expected_url = f"{provider.base_url}/text-to-speech/{expected_voice_id}"
        actual_url = call_args[0][0]  # First positional argument is the URL
        assert actual_url == expected_url
        
        # Check headers
        headers = call_args[1]["headers"]
        assert headers["xi-api-key"] == "test_key"
        assert headers["Accept"] == "audio/mpeg"
        assert headers["Content-Type"] == "application/json"
        
        # Check data
        data = call_args[1]["json"]
        assert data["text"] == "Hello world"
        assert data["model_id"] == "eleven_monolingual_v1"
        assert "voice_settings" in data
        
    @patch('tts.elevenlabs.requests.post')
    def test_synthesize_with_custom_voice_id(self, mock_post):
        """Test synthesis with custom voice ID."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_audio_data"
        mock_post.return_value = mock_response
        
        provider = ElevenLabsProvider(api_key="test_key")
        custom_voice_id = "CustomVoiceID123"
        
        result = provider.synthesize("Hello", custom_voice_id)
        
        # Should use custom voice ID directly (not mapped)
        call_args = mock_post.call_args
        expected_url = f"{provider.base_url}/text-to-speech/{custom_voice_id}"
        actual_url = call_args[0][0]
        assert actual_url == expected_url
        
    @patch('tts.elevenlabs.requests.post')
    def test_synthesize_with_kwargs(self, mock_post):
        """Test synthesis with additional kwargs."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_audio_data"
        mock_post.return_value = mock_response
        
        provider = ElevenLabsProvider(api_key="test_key")
        result = provider.synthesize("Hello", "adam", style=0.3)
        
        # Check that style was passed to voice_settings
        call_args = mock_post.call_args
        data = call_args[1]["json"]
        assert data["voice_settings"]["style"] == 0.3
        
    def test_synthesize_no_api_key(self):
        """Test synthesis fails without API key."""
        provider = ElevenLabsProvider(api_key=None)
        
        with pytest.raises(RuntimeError, match="ElevenLabs API key not configured"):
            provider.synthesize("Hello", "adam")
            
    @patch('tts.elevenlabs.requests.post')
    def test_synthesize_api_error(self, mock_post):
        """Test synthesis handles API errors."""
        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_post.return_value = mock_response
        
        provider = ElevenLabsProvider(api_key="invalid_key")
        
        with pytest.raises(RuntimeError, match="ElevenLabs API error: 401"):
            provider.synthesize("Hello", "adam")
            
    @patch('tts.elevenlabs.requests.post')
    def test_synthesize_network_error(self, mock_post):
        """Test synthesis handles network errors."""
        mock_post.side_effect = requests.RequestException("Network error")
        
        provider = ElevenLabsProvider(api_key="test_key")
        
        with pytest.raises(requests.RequestException):
            provider.synthesize("Hello", "adam")
            
    @patch('tts.elevenlabs.requests.get')
    def test_get_available_voices_success(self, mock_get):
        """Test getting available voices from API."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "voices": [
                {"voice_id": "voice1", "name": "Voice 1"},
                {"voice_id": "voice2", "name": "Voice 2"},
                {"voice_id": "voice3", "name": "Voice 3"}
            ]
        }
        mock_get.return_value = mock_response
        
        provider = ElevenLabsProvider(api_key="test_key")
        voices = provider.get_available_voices()
        
        assert voices == ["voice1", "voice2", "voice3"]
        
        # Verify API call
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        actual_url = call_args[0][0]
        assert actual_url == f"{provider.base_url}/voices"
        assert call_args[1]["headers"]["xi-api-key"] == "test_key"
        
    @patch('tts.elevenlabs.requests.get')
    def test_get_available_voices_api_error(self, mock_get):
        """Test getting voices handles API errors gracefully."""
        mock_response = Mock()
        mock_response.status_code = 401
        mock_get.return_value = mock_response
        
        provider = ElevenLabsProvider(api_key="test_key")
        voices = provider.get_available_voices()
        
        # Should fall back to default voice map
        assert voices == list(provider.voice_map.keys())
        
    @patch('tts.elevenlabs.requests.get')
    def test_get_available_voices_network_error(self, mock_get):
        """Test getting voices handles network errors gracefully."""
        mock_get.side_effect = requests.RequestException("Network error")
        
        provider = ElevenLabsProvider(api_key="test_key")
        voices = provider.get_available_voices()
        
        # Should fall back to default voice map
        assert voices == list(provider.voice_map.keys())
        
    def test_get_available_voices_no_api_key(self):
        """Test getting voices without API key."""
        provider = ElevenLabsProvider(api_key=None)
        voices = provider.get_available_voices()
        
        # Should return default voice map
        assert voices == list(provider.voice_map.keys())
        
    def test_voice_mapping_case_handling(self):
        """Test voice mapping handles case correctly."""
        provider = ElevenLabsProvider(api_key="test_key")
        
        # Test that voice mapping handles lowercase
        adam_id = provider.voice_map.get("adam")
        assert adam_id is not None
        
        # Test that synthesize handles case conversion
        with patch('tts.elevenlabs.requests.post') as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.content = b"audio"
            mock_post.return_value = mock_response
            
            # Should work with uppercase
            provider.synthesize("Hello", "ADAM")
            
            # Should have converted to lowercase for mapping
            call_args = mock_post.call_args
            expected_url = f"{provider.base_url}/text-to-speech/{adam_id}"
            actual_url = call_args[0][0]
            assert actual_url == expected_url
            
    def test_voice_settings_defaults(self):
        """Test default voice settings are applied."""
        provider = ElevenLabsProvider(api_key="test_key")
        
        with patch('tts.elevenlabs.requests.post') as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.content = b"audio"
            mock_post.return_value = mock_response
            
            provider.synthesize("Hello", "adam")
            
            call_args = mock_post.call_args
            voice_settings = call_args[1]["json"]["voice_settings"]
            
            assert voice_settings["stability"] == 0.5
            assert voice_settings["similarity_boost"] == 0.5
            assert voice_settings["style"] == 0.0  # Default when not provided
            assert voice_settings["use_speaker_boost"] is True
            
    def test_long_text_handling(self):
        """Test handling of long text input."""
        provider = ElevenLabsProvider(api_key="test_key")
        
        # Create a long text string
        long_text = "This is a very long piece of text. " * 100
        
        with patch('tts.elevenlabs.requests.post') as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.content = b"audio_data"
            mock_post.return_value = mock_response
            
            result = provider.synthesize(long_text, "adam")
            
            # Should handle long text without issues
            assert result == b"audio_data"
            
            # Verify the full text was sent
            call_args = mock_post.call_args
            assert call_args[1]["json"]["text"] == long_text
            
    def test_special_characters_in_text(self):
        """Test handling of special characters in text."""
        provider = ElevenLabsProvider(api_key="test_key")
        
        special_text = "Hello! How are you? I'm fine. Let's test \"quotes\" and (parentheses)."
        
        with patch('tts.elevenlabs.requests.post') as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.content = b"audio_data"
            mock_post.return_value = mock_response
            
            result = provider.synthesize(special_text, "adam")
            
            # Should handle special characters
            assert result == b"audio_data"
            
            call_args = mock_post.call_args
            assert call_args[1]["json"]["text"] == special_text