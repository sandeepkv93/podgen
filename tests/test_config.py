"""Tests for the configuration module."""
import pytest
import os
from utils.config import Config


class TestConfig:
    """Test cases for Config class."""
    
    def test_config_initialization(self):
        """Test basic config initialization."""
        config = Config()
        
        assert config.default_speech_rate == 1.0
        assert config.default_pause_scale == 1.0
        assert config.default_segment_pause == 2.0
        assert config.default_speaker_pause == 0.8
        assert config.default_sentence_pause == 0.3
        
    def test_config_with_env_vars(self, mock_env_vars):
        """Test config reads environment variables."""
        config = Config()
        assert config.elevenlabs_api_key == "test_api_key_12345"
        
    def test_config_without_env_vars(self):
        """Test config handles missing environment variables."""
        # Temporarily remove env var if it exists
        original_key = os.environ.get('ELEVENLABS_API_KEY')
        if 'ELEVENLABS_API_KEY' in os.environ:
            del os.environ['ELEVENLABS_API_KEY']
        
        try:
            config = Config()
            assert config.elevenlabs_api_key is None
        finally:
            # Restore original value
            if original_key:
                os.environ['ELEVENLABS_API_KEY'] = original_key
                
    def test_parse_speaker_mapping_basic(self):
        """Test basic speaker mapping parsing."""
        config = Config()
        mapping_str = "Alex=system:alex,Ben=bark:man_1"
        
        result = config.parse_speaker_mapping(mapping_str)
        
        expected = {
            "Alex": ("system", "alex"),
            "Ben": ("bark", "man_1")
        }
        assert result == expected
        
    def test_parse_speaker_mapping_empty(self):
        """Test parsing empty speaker mapping."""
        config = Config()
        result = config.parse_speaker_mapping("")
        assert result == {}
        
        result = config.parse_speaker_mapping(None)
        assert result == {}
        
    def test_parse_speaker_mapping_no_provider(self):
        """Test speaker mapping without provider defaults to coqui."""
        config = Config()
        mapping_str = "Alex=adam,Ben=antoni"
        
        result = config.parse_speaker_mapping(mapping_str)
        
        expected = {
            "Alex": ("coqui", "adam"),
            "Ben": ("coqui", "antoni")
        }
        assert result == expected
        
    def test_parse_speaker_mapping_whitespace(self):
        """Test speaker mapping handles whitespace correctly."""
        config = Config()
        mapping_str = " Alex = system : alex , Ben = bark : man_1 "
        
        result = config.parse_speaker_mapping(mapping_str)
        
        expected = {
            "Alex": ("system", "alex"),
            "Ben": ("bark", "man_1")
        }
        assert result == expected
        
    def test_parse_speaker_mapping_malformed(self):
        """Test speaker mapping handles malformed input gracefully."""
        config = Config()
        
        # Missing equals sign
        result = config.parse_speaker_mapping("Alex system:alex")
        assert result == {}
        
        # Multiple colons
        result = config.parse_speaker_mapping("Alex=system:bark:adam")
        expected = {"Alex": ("system", "bark:adam")}
        assert result == expected
        
    def test_parse_speaker_mapping_complex(self):
        """Test complex speaker mapping with various formats."""
        config = Config()
        mapping_str = "Alex=elevenlabs:adam,Ben=bark:man_1,Sarah=coqui:jenny,Mike=daniel"
        
        result = config.parse_speaker_mapping(mapping_str)
        
        expected = {
            "Alex": ("elevenlabs", "adam"),
            "Ben": ("bark", "man_1"),
            "Sarah": ("coqui", "jenny"),
            "Mike": ("coqui", "daniel")  # No provider specified, defaults to coqui
        }
        assert result == expected
        
    def test_get_default_voices(self):
        """Test getting default voice mappings."""
        config = Config()
        defaults = config.get_default_voices()
        
        assert isinstance(defaults, dict)
        assert len(defaults) > 0
        
        # Check that common speakers have mappings
        assert "Alex" in defaults
        assert "Ben" in defaults
        
        # Check format of mappings
        for speaker, mapping in defaults.items():
            assert isinstance(mapping, tuple)
            assert len(mapping) == 2
            provider, voice = mapping
            assert isinstance(provider, str)
            assert isinstance(voice, str)
            assert provider in ["coqui", "bark", "system", "elevenlabs"]
            
    def test_default_voices_coverage(self):
        """Test that default voices cover common speaker names."""
        config = Config()
        defaults = config.get_default_voices()
        
        common_speakers = ["Alex", "Ben", "Sarah", "Mike", "Emma", "David"]
        for speaker in common_speakers:
            assert speaker in defaults, f"Missing default voice for {speaker}"
            
    def test_voice_mapping_consistency(self):
        """Test that voice mappings are consistent with available providers."""
        config = Config()
        defaults = config.get_default_voices()
        
        # All providers should be known TTS providers
        known_providers = {"coqui", "bark", "system", "elevenlabs"}
        for speaker, (provider, voice) in defaults.items():
            assert provider in known_providers, f"Unknown provider {provider} for {speaker}"
            
    def test_speaker_mapping_edge_cases(self):
        """Test edge cases in speaker mapping parsing."""
        config = Config()
        
        # Empty speaker name (implementation allows this)
        result = config.parse_speaker_mapping("=system:alex")
        assert result == {"": ("system", "alex")}
        
        # Empty voice spec
        result = config.parse_speaker_mapping("Alex=")
        expected = {"Alex": ("coqui", "")}
        assert result == expected
        
        # Only commas
        result = config.parse_speaker_mapping(",,,")
        assert result == {}
        
        # Mixed valid and invalid (implementation includes empty speaker name)
        result = config.parse_speaker_mapping("Alex=system:alex,=invalid,Ben=bark:man_1")
        expected = {
            "Alex": ("system", "alex"),
            "": ("coqui", "invalid"),  # Empty speaker name is included
            "Ben": ("bark", "man_1")
        }
        assert result == expected
        
    def test_configuration_immutability(self):
        """Test that default configuration values aren't accidentally modified."""
        config1 = Config()
        config2 = Config()
        
        # Modify one config's values
        config1.default_speech_rate = 2.0
        config1.default_pause_scale = 0.5
        
        # Other config should be unaffected
        assert config2.default_speech_rate == 1.0
        assert config2.default_pause_scale == 1.0
        
    def test_voice_mapping_case_sensitivity(self):
        """Test speaker mapping is case sensitive for speaker names."""
        config = Config()
        mapping_str = "alex=system:alex,Alex=bark:man_1"
        
        result = config.parse_speaker_mapping(mapping_str)
        
        # Should have both lowercase and uppercase Alex
        assert "alex" in result
        assert "Alex" in result
        assert result["alex"] != result["Alex"]