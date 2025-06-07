"""
Configuration utilities for podcast generator.
"""
import os
from typing import Dict, Optional
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Configuration management for the podcast generator."""
    
    def __init__(self):
        self.elevenlabs_api_key = os.getenv('ELEVENLABS_API_KEY')
        self.default_speech_rate = 1.0
        self.default_pause_scale = 1.0
        self.default_segment_pause = 2.0
        self.default_speaker_pause = 0.8
        self.default_sentence_pause = 0.3
        
    def parse_speaker_mapping(self, speaker_map_str: str) -> Dict[str, tuple]:
        """
        Parse speaker mapping string into dict.
        Format: "Alex=elevenlabs:adam,Ben=coqui:en_us_001"
        Returns: {"Alex": ("elevenlabs", "adam"), "Ben": ("coqui", "en_us_001")}
        """
        mapping = {}
        if not speaker_map_str:
            return mapping
            
        pairs = speaker_map_str.split(',')
        for pair in pairs:
            if '=' not in pair:
                continue
            speaker, voice_spec = pair.split('=', 1)
            speaker = speaker.strip()
            
            if ':' in voice_spec:
                provider, voice_id = voice_spec.split(':', 1)
                mapping[speaker] = (provider.strip(), voice_id.strip())
            else:
                # Default to coqui if no provider specified
                mapping[speaker] = ('coqui', voice_spec.strip())
        
        return mapping
    
    def get_default_voices(self) -> Dict[str, tuple]:
        """Get default voice mappings for common speaker names."""
        return {
            'Alex': ('system', 'alex'),
            'Ben': ('bark', 'man_1'),
            'Sarah': ('system', 'samantha'),
            'Mike': ('system', 'tom'),
            'Emma': ('system', 'allison'),
            'David': ('bark', 'announcer')
        }