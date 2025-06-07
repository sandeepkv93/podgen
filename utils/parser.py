"""
Script parser for podcast generation.
Parses script files with speaker labels and metadata.
"""
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ScriptSegment:
    speaker: str
    text: str
    segment_title: Optional[str] = None


@dataclass
class ParsedScript:
    title: Optional[str] = None
    intro_music: Optional[str] = None
    outro_music: Optional[str] = None
    segments: List[ScriptSegment] = None
    
    def __post_init__(self):
        if self.segments is None:
            self.segments = []


class ScriptParser:
    def __init__(self):
        self.speaker_pattern = re.compile(r'^([A-Za-z]+):\s*(.*)')
        self.metadata_pattern = re.compile(r'^([A-Za-z\s]+):\s*(.*)')
        self.segment_pattern = re.compile(r'^Segment\s+\d+:\s*(.*)')
    
    def parse_file(self, file_path: str) -> ParsedScript:
        """Parse a script file and return structured data."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.parse_content(content)
    
    def parse_content(self, content: str) -> ParsedScript:
        """Parse script content and return structured data."""
        lines = content.strip().split('\n')
        script = ParsedScript()
        current_segment_title = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for metadata
            if line.startswith('Episode Title:'):
                script.title = line.split(':', 1)[1].strip()
                continue
            elif line.startswith('Intro Music:'):
                script.intro_music = line.split(':', 1)[1].strip()
                continue
            elif line.startswith('Outro Music:'):
                script.outro_music = line.split(':', 1)[1].strip()
                continue
            
            # Check for segment headers
            segment_match = self.segment_pattern.match(line)
            if segment_match:
                current_segment_title = segment_match.group(1)
                continue
            
            # Check for speaker lines
            speaker_match = self.speaker_pattern.match(line)
            if speaker_match:
                speaker = speaker_match.group(1)
                text = speaker_match.group(2)
                
                segment = ScriptSegment(
                    speaker=speaker,
                    text=text,
                    segment_title=current_segment_title
                )
                script.segments.append(segment)
                current_segment_title = None  # Reset after first speaker in segment
        
        return script
    
    def get_speakers(self, script: ParsedScript) -> List[str]:
        """Get unique list of speakers from the script."""
        speakers = set()
        for segment in script.segments:
            speakers.add(segment.speaker)
        return sorted(list(speakers))
    
    def validate_speaker_mapping(self, script: ParsedScript, speaker_map: Dict[str, str]) -> List[str]:
        """Validate that all speakers in script have voice mappings."""
        speakers = self.get_speakers(script)
        missing_speakers = []
        
        for speaker in speakers:
            if speaker not in speaker_map:
                missing_speakers.append(speaker)
        
        return missing_speakers