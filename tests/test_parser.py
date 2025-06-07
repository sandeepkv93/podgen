"""Tests for the script parser module."""
import pytest
from pathlib import Path
from utils.parser import ScriptParser, ParsedScript, ScriptSegment


class TestScriptParser:
    """Test cases for ScriptParser class."""
    
    def test_parse_basic_script(self, sample_script_content: str):
        """Test parsing a basic script with speakers and segments."""
        parser = ScriptParser()
        result = parser.parse_content(sample_script_content)
        
        assert isinstance(result, ParsedScript)
        assert result.title == "Test Episode"
        assert result.intro_music == "intro.mp3"
        assert len(result.segments) > 0
        
        # Check first dialogue segment
        dialogue_segments = [s for s in result.segments if s.speaker]
        assert len(dialogue_segments) >= 2
        assert dialogue_segments[0].speaker == "Alex"
        assert "Welcome to our test podcast" in dialogue_segments[0].text
        
    def test_parse_complex_script(self, complex_script_content: str):
        """Test parsing a complex script with multiple speakers and segments."""
        parser = ScriptParser()
        result = parser.parse_content(complex_script_content)
        
        assert result.title == "Complex Test Episode"
        assert result.intro_music == "assets/intro.mp3"
        assert result.outro_music == "assets/outro.mp3"
        
        # Check for all speakers
        speakers = {s.speaker for s in result.segments if s.speaker}
        assert "Alex" in speakers
        assert "Ben" in speakers
        assert "Sarah" in speakers
        
        # Check for segment headers
        segment_headers = [s for s in result.segments if s.segment_title]
        assert len(segment_headers) >= 3
        assert any("First Topic" in s.segment_title for s in segment_headers)
        
    def test_parse_file(self, sample_script_file: Path):
        """Test parsing script from file."""
        parser = ScriptParser()
        result = parser.parse_file(str(sample_script_file))
        
        assert isinstance(result, ParsedScript)
        assert result.title == "Test Episode"
        
    def test_parse_nonexistent_file(self):
        """Test parsing a file that doesn't exist."""
        parser = ScriptParser()
        with pytest.raises(FileNotFoundError):
            parser.parse_file("nonexistent_file.txt")
            
    def test_parse_empty_script(self, empty_script_content: str):
        """Test parsing an empty script."""
        parser = ScriptParser()
        result = parser.parse_content(empty_script_content)
        
        assert isinstance(result, ParsedScript)
        assert result.title is None
        assert len(result.segments) == 0
        
    def test_parse_minimal_script(self, minimal_script_content: str):
        """Test parsing a minimal valid script."""
        parser = ScriptParser()
        result = parser.parse_content(minimal_script_content)
        
        assert isinstance(result, ParsedScript)
        assert len(result.segments) == 1
        assert result.segments[0].speaker == "Alex"
        assert result.segments[0].text == "Hello world."
        
    def test_parse_malformed_script(self, malformed_script_content: str):
        """Test parsing a malformed script handles gracefully."""
        parser = ScriptParser()
        result = parser.parse_content(malformed_script_content)
        
        # Should still create a result but may have empty segments
        assert isinstance(result, ParsedScript)
        assert result.title == "Malformed Episode"
        
        # Filter out empty/invalid segments
        valid_segments = [s for s in result.segments if s.speaker and s.text.strip()]
        assert len(valid_segments) >= 2  # Should have Alex and Ben's valid lines
        
    def test_get_speakers(self, complex_script_content: str):
        """Test extracting unique speakers from a script."""
        parser = ScriptParser()
        result = parser.parse_content(complex_script_content)
        speakers = parser.get_speakers(result)
        
        assert isinstance(speakers, list)
        assert "Alex" in speakers
        assert "Ben" in speakers
        assert "Sarah" in speakers
        assert len(speakers) == 3
        
    def test_validate_speaker_mapping_valid(self, sample_script_content: str):
        """Test speaker mapping validation with valid mapping."""
        parser = ScriptParser()
        result = parser.parse_content(sample_script_content)
        
        speaker_mapping = {
            "Alex": ("system", "alex"),
            "Ben": ("bark", "man_1")
        }
        
        missing = parser.validate_speaker_mapping(result, speaker_mapping)
        assert len(missing) == 0
        
    def test_validate_speaker_mapping_missing(self, complex_script_content: str):
        """Test speaker mapping validation with missing speakers."""
        parser = ScriptParser()
        result = parser.parse_content(complex_script_content)
        
        speaker_mapping = {
            "Alex": ("system", "alex"),
            "Ben": ("bark", "man_1")
            # Missing Sarah
        }
        
        missing = parser.validate_speaker_mapping(result, speaker_mapping)
        assert "Sarah" in missing
        
    def test_segment_creation(self):
        """Test ScriptSegment creation and properties."""
        segment = ScriptSegment(
            speaker="TestSpeaker",
            text="Test content",
            segment_title="Test Segment"
        )
        
        assert segment.speaker == "TestSpeaker"
        assert segment.text == "Test content"
        assert segment.segment_title == "Test Segment"
        
    def test_parsed_script_creation(self):
        """Test ParsedScript creation and properties."""
        segments = [
            ScriptSegment(speaker="Alex", text="Hello"),
            ScriptSegment(speaker="Ben", text="Hi there")
        ]
        
        script = ParsedScript(
            title="Test Title",
            intro_music="intro.mp3",
            outro_music="outro.mp3",
            segments=segments
        )
        
        assert script.title == "Test Title"
        assert script.intro_music == "intro.mp3"
        assert script.outro_music == "outro.mp3"
        assert len(script.segments) == 2
        
    def test_whitespace_handling(self):
        """Test that parser handles whitespace correctly."""
        content = """
        
Alex:    Hello with extra spaces   

Ben:
    Multi-line
    content here
    
        """
        
        parser = ScriptParser()
        result = parser.parse_content(content)
        
        dialogue_segments = [s for s in result.segments if s.speaker]
        assert len(dialogue_segments) >= 2
        
        alex_segment = next(s for s in dialogue_segments if s.speaker == "Alex")
        assert alex_segment.text.strip() == "Hello with extra spaces"
        
    def test_special_characters(self):
        """Test parser handles special characters correctly."""
        content = """Alex: Hello! How are you? I'm doing great.

Ben: That's wonderful – I'm excited about this project.

Alex: Let's discuss the "implementation" strategy (version 2.0).
"""
        
        parser = ScriptParser()
        result = parser.parse_content(content)
        
        dialogue_segments = [s for s in result.segments if s.speaker]
        assert len(dialogue_segments) == 3
        
        # Check special characters are preserved
        ben_segment = next(s for s in dialogue_segments if s.speaker == "Ben" and "wonderful" in s.text)
        assert "–" in ben_segment.text
        
        alex_segment = next(s for s in dialogue_segments if "implementation" in s.text)
        assert '"implementation"' in alex_segment.text
        assert "(version 2.0)" in alex_segment.text