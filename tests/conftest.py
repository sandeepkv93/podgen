"""Pytest configuration and shared fixtures."""
import tempfile
import os
from pathlib import Path
from typing import Generator
import pytest
from pydub import AudioSegment


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_script_content() -> str:
    """Sample podcast script content for testing."""
    return """Episode Title: Test Episode
Intro Music: intro.mp3

Alex: Welcome to our test podcast.

Ben: Thanks Alex! Today we're testing the system.

Segment 1: Introduction

Alex: Let's dive into the technical details.

Ben: Absolutely. The architecture is fascinating.

Alex: That's all for today!
"""


@pytest.fixture
def sample_script_file(temp_dir: Path, sample_script_content: str) -> Path:
    """Create a sample script file for testing."""
    script_file = temp_dir / "test_script.txt"
    script_file.write_text(sample_script_content)
    return script_file


@pytest.fixture
def sample_audio_segment() -> AudioSegment:
    """Create a sample audio segment for testing."""
    # Create 1 second of tone at 44.1kHz instead of silence
    from pydub.generators import Sine
    return Sine(440).to_audio_segment(duration=1000).set_frame_rate(44100).apply_gain(-20)


@pytest.fixture
def sample_audio_file(temp_dir: Path, sample_audio_segment: AudioSegment) -> Path:
    """Create a sample audio file for testing."""
    audio_file = temp_dir / "test_audio.wav"
    sample_audio_segment.export(str(audio_file), format="wav")
    return audio_file


@pytest.fixture
def mock_env_vars():
    """Mock environment variables for testing."""
    original_env = os.environ.copy()
    test_env = {
        'ELEVENLABS_API_KEY': 'test_api_key_12345'
    }
    os.environ.update(test_env)
    yield test_env
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def complex_script_content() -> str:
    """Complex script with multiple speakers and segments."""
    return """Episode Title: Complex Test Episode
Intro Music: assets/intro.mp3
Outro Music: assets/outro.mp3

Alex: Welcome to our complex test scenario.

Ben: This tests multiple speakers and segments.

Sarah: I'm a third speaker in this conversation.

Segment 1: First Topic

Alex: Let's discuss the first topic in detail.

Ben: The implementation involves several key components.

Sarah: I agree with both perspectives.

Segment 2: Technical Deep Dive

Alex: Now for the technical implementation.

Ben: The system architecture is quite complex.

Segment 3: Conclusion

Sarah: Let's wrap up our discussion.

Alex: Thanks everyone for joining!

Ben: Until next time!
"""


@pytest.fixture
def malformed_script_content() -> str:
    """Malformed script content for error testing."""
    return """Episode Title: Malformed Episode

: Missing speaker name

Alex: Normal line

: Another missing speaker

Ben This line is missing the colon

Alex: Normal line again
"""


@pytest.fixture
def empty_script_content() -> str:
    """Empty script content for edge case testing."""
    return ""


@pytest.fixture
def minimal_script_content() -> str:
    """Minimal valid script content."""
    return "Alex: Hello world."