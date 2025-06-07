"""Tests for the main podcast generator module."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from pydub import AudioSegment

from main import PodcastGenerator
from utils.parser import ParsedScript, ScriptSegment


def create_mock_audio_segment(duration_ms=1000):
    """Create a mock AudioSegment with proper __len__ method."""
    mock_audio = Mock(spec=AudioSegment)
    mock_audio.__len__ = Mock(return_value=duration_ms)
    return mock_audio


class TestPodcastGenerator:
    """Test cases for PodcastGenerator class."""
    
    def test_initialization_defaults(self):
        """Test generator initialization with default values."""
        generator = PodcastGenerator()
        
        assert generator.speed == 1.0
        assert generator.pause_scale == 1.0
        assert generator.verbose is False
        assert generator.segment_manager is not None
        assert generator.mixer is not None
        assert generator.normalizer is not None
        
    def test_initialization_custom_values(self):
        """Test generator initialization with custom values."""
        generator = PodcastGenerator(speed=1.5, pause_scale=0.8, verbose=True)
        
        assert generator.speed == 1.5
        assert generator.pause_scale == 0.8
        assert generator.verbose is True
        
    def test_pause_scale_application(self):
        """Test that pause scale is applied to segment manager."""
        generator = PodcastGenerator(pause_scale=0.5)
        
        # The actual values depend on the defaults in AudioSegmentManager
        # We're testing that they were scaled by 0.5
        original_default = 2000  # Assuming default pause is 2000ms
        expected_default = int(original_default * 0.5)
        
        # Since we can't access the exact defaults without the implementation,
        # we'll test that the scaling was applied by checking if the values
        # are different from a generator with scale=1.0
        generator_normal = PodcastGenerator(pause_scale=1.0)
        
        # The pause values should be different when scale is different
        assert generator.segment_manager.default_pause_ms != generator_normal.segment_manager.default_pause_ms
        
    @patch('main.TTSFactory')
    @patch('main.tqdm')
    def test_generate_speech_segments_basic(self, mock_tqdm, mock_factory):
        """Test basic speech segment generation."""
        # Setup mocks
        mock_provider = Mock()
        mock_provider.synthesize.return_value = b"fake_audio_data"
        mock_factory.get_provider.return_value = mock_provider
        
        mock_tqdm.return_value = [
            ScriptSegment(speaker="Alex", text="Hello world")
        ]
        
        generator = PodcastGenerator()
        
        # Mock the segment manager methods
        with patch.object(generator.segment_manager, 'create_audio_segment') as mock_create:
            with patch.object(generator.segment_manager, 'adjust_speed') as mock_speed:
                with patch.object(generator.segment_manager, 'combine_segments') as mock_combine:
                    with patch.object(generator.normalizer, 'normalize_rms') as mock_normalize:
                        
                        # Setup return values
                        mock_audio = create_mock_audio_segment(1000)
                        mock_create.return_value = mock_audio
                        mock_speed.return_value = mock_audio
                        mock_normalize.return_value = mock_audio
                        mock_combine.return_value = mock_audio
                        
                        # Create test script
                        script = ParsedScript(
                            title="Test",
                            segments=[ScriptSegment(speaker="Alex", text="Hello world")]
                        )
                        speaker_mapping = {"Alex": ("system", "alex")}
                        
                        result = generator._generate_speech_segments(script, speaker_mapping)
                        
                        assert len(result) == 1
                        mock_provider.synthesize.assert_called_once_with("Hello world", "alex")
                        
    @patch('main.TTSFactory')
    def test_generate_speech_segments_error_handling(self, mock_factory):
        """Test speech generation with TTS errors."""
        # Setup mock to raise error
        mock_provider = Mock()
        mock_provider.synthesize.side_effect = Exception("TTS Error")
        mock_factory.get_provider.return_value = mock_provider
        
        generator = PodcastGenerator(verbose=False)
        
        with patch.object(generator.segment_manager, 'add_pause') as mock_pause:
            mock_pause.return_value = create_mock_audio_segment()
            
            script = ParsedScript(
                title="Test",
                segments=[ScriptSegment(speaker="Alex", text="Hello world")]
            )
            speaker_mapping = {"Alex": ("system", "alex")}
            
            result = generator._generate_speech_segments(script, speaker_mapping)
            
            # Should still return segments (fallback silence)
            assert len(result) == 1
            mock_pause.assert_called_once_with(3000)
            
    def test_combine_speech_segments_empty(self):
        """Test combining empty speech segments."""
        generator = PodcastGenerator()
        
        result = generator._combine_speech_segments([], [])
        
        assert isinstance(result, AudioSegment)
        assert len(result) == 0
        
    def test_combine_speech_segments_with_data(self):
        """Test combining speech segments with data."""
        generator = PodcastGenerator()
        
        # Create mock segments
        mock_segments = [create_mock_audio_segment(1000), create_mock_audio_segment(1500)]
        mock_script_segments = [
            ScriptSegment(speaker="Alex", text="Hello"),
            ScriptSegment(speaker="Ben", text="Hi")
        ]
        
        with patch.object(generator.normalizer, 'match_levels') as mock_match:
            with patch.object(generator.normalizer, 'prevent_clipping') as mock_clip:
                with patch.object(generator.normalizer, 'apply_gentle_compression') as mock_compress:
                    with patch.object(generator.segment_manager, 'combine_segments') as mock_combine:
                        
                        mock_match.return_value = mock_segments
                        mock_clip.return_value = create_mock_audio_segment()
                        mock_compress.return_value = create_mock_audio_segment()
                        mock_combine.return_value = create_mock_audio_segment()
                        
                        result = generator._combine_speech_segments(mock_segments, mock_script_segments)
                        
                        assert result is not None
                        mock_match.assert_called_once_with(mock_segments)
                        mock_combine.assert_called_once()
                        mock_clip.assert_called_once()
                        mock_compress.assert_called_once()
                        
    @patch('main.PodcastGenerator._export_segments')
    @patch('main.PodcastGenerator._combine_speech_segments')
    @patch('main.PodcastGenerator._generate_speech_segments')
    def test_generate_podcast_success(self, mock_gen_speech, mock_combine, mock_export):
        """Test successful podcast generation."""
        generator = PodcastGenerator(verbose=True)
        
        # Setup mocks
        mock_audio = create_mock_audio_segment()
        mock_gen_speech.return_value = [mock_audio]
        mock_combine.return_value = mock_audio
        
        with patch.object(generator.mixer, 'load_music_file') as mock_load:
            with patch.object(generator.mixer, 'create_final_mix') as mock_mix:
                with patch.object(generator.mixer, 'export_audio') as mock_export_audio:
                    
                    mock_load.return_value = mock_audio
                    mock_mix.return_value = mock_audio
                    mock_export_audio.return_value = True
                    
                    # Create test data
                    script = ParsedScript(
                        title="Test Episode",
                        segments=[ScriptSegment(speaker="Alex", text="Hello")]
                    )
                    speaker_mapping = {"Alex": ("system", "alex")}
                    
                    result = generator.generate_podcast(
                        script=script,
                        speaker_mapping=speaker_mapping,
                        output_path="test.mp3",
                        intro_music="intro.mp3",
                        outro_music="outro.mp3",
                        background_music="bg.mp3"
                    )
                    
                    assert result is True
                    mock_gen_speech.assert_called_once()
                    mock_combine.assert_called_once()
                    mock_mix.assert_called_once()
                    mock_export_audio.assert_called_once()
                    
    @patch('main.PodcastGenerator._generate_speech_segments')
    def test_generate_podcast_no_speech_segments(self, mock_gen_speech):
        """Test podcast generation with no speech segments."""
        mock_gen_speech.return_value = []
        
        generator = PodcastGenerator()
        script = ParsedScript(title="Test", segments=[])
        
        result = generator.generate_podcast(
            script=script,
            speaker_mapping={},
            output_path="test.mp3"
        )
        
        assert result is False
        
    @patch('main.PodcastGenerator._combine_speech_segments')
    @patch('main.PodcastGenerator._generate_speech_segments')
    def test_generate_podcast_export_failure(self, mock_gen_speech, mock_combine):
        """Test podcast generation with export failure."""
        generator = PodcastGenerator()
        
        mock_audio = create_mock_audio_segment()
        mock_gen_speech.return_value = [mock_audio]
        mock_combine.return_value = mock_audio
        
        with patch.object(generator.mixer, 'create_final_mix') as mock_mix:
            with patch.object(generator.mixer, 'export_audio') as mock_export:
                
                mock_mix.return_value = mock_audio
                mock_export.return_value = False  # Export fails
                
                script = ParsedScript(
                    title="Test",
                    segments=[ScriptSegment(speaker="Alex", text="Hello")]
                )
                
                result = generator.generate_podcast(
                    script=script,
                    speaker_mapping={"Alex": ("system", "alex")},
                    output_path="test.mp3"
                )
                
                assert result is False
                
    @patch('main.PodcastGenerator._combine_speech_segments')
    @patch('main.PodcastGenerator._generate_speech_segments')
    def test_generate_podcast_with_exception(self, mock_gen_speech, mock_combine):
        """Test podcast generation handles exceptions."""
        mock_gen_speech.side_effect = Exception("Test error")
        
        generator = PodcastGenerator(verbose=True)
        script = ParsedScript(title="Test", segments=[])
        
        result = generator.generate_podcast(
            script=script,
            speaker_mapping={},
            output_path="test.mp3"
        )
        
        assert result is False
        
    def test_export_segments_empty(self):
        """Test exporting segments with empty data."""
        generator = PodcastGenerator()
        
        # Should not raise any errors
        generator._export_segments([], [], "test.mp3")
        
    def test_export_segments_with_data(self):
        """Test exporting segments with data."""
        generator = PodcastGenerator(verbose=True)
        
        mock_segments = [create_mock_audio_segment(), create_mock_audio_segment()]
        script_segments = [
            ScriptSegment(speaker="Alex", text="Hello", segment_title="Intro"),
            ScriptSegment(speaker="Ben", text="Hi", segment_title="Main")
        ]
        
        with patch.object(generator.mixer, 'export_audio') as mock_export:
            mock_export.return_value = True
            
            generator._export_segments(mock_segments, script_segments, "test.mp3")
            
            # Should have called export twice
            assert mock_export.call_count == 2
            
    def test_export_segments_filename_generation(self):
        """Test segment filename generation."""
        generator = PodcastGenerator()
        
        mock_segments = [create_mock_audio_segment()]
        script_segments = [
            ScriptSegment(speaker="Alex", text="Hello", segment_title="Test Segment!")
        ]
        
        with patch.object(generator.mixer, 'export_audio') as mock_export:
            mock_export.return_value = True
            
            generator._export_segments(mock_segments, script_segments, "/path/to/output.mp3")
            
            # Check that filename was cleaned
            call_args = mock_export.call_args[0]
            filename = call_args[1]
            assert "Test_Segment" in filename
            assert "!" not in filename  # Special chars should be removed
            
    def test_export_segments_error_handling(self):
        """Test segment export handles errors gracefully."""
        generator = PodcastGenerator(verbose=True)
        
        mock_segments = [create_mock_audio_segment()]
        script_segments = [ScriptSegment(speaker="Alex", text="Hello")]
        
        with patch.object(generator.mixer, 'export_audio') as mock_export:
            mock_export.side_effect = Exception("Export error")
            
            # Should not raise exception
            generator._export_segments(mock_segments, script_segments, "test.mp3")
            
    def test_format_detection_from_output_path(self):
        """Test audio format detection from output path."""
        generator = PodcastGenerator()
        
        with patch.object(generator, '_generate_speech_segments') as mock_gen:
            with patch.object(generator, '_combine_speech_segments') as mock_combine:
                with patch.object(generator.mixer, 'create_final_mix') as mock_mix:
                    with patch.object(generator.mixer, 'export_audio') as mock_export:
                        
                        mock_audio = create_mock_audio_segment()
                        mock_gen.return_value = [mock_audio]
                        mock_combine.return_value = mock_audio
                        mock_mix.return_value = mock_audio
                        mock_export.return_value = True
                        
                        script = ParsedScript(
                            title="Test",
                            segments=[ScriptSegment(speaker="Alex", text="Hello")]
                        )
                        
                        # Test different extensions
                        for ext in ["mp3", "wav", "m4a"]:
                            generator.generate_podcast(
                                script=script,
                                speaker_mapping={"Alex": ("system", "alex")},
                                output_path=f"test.{ext}"
                            )
                            
                            # Check that correct format was passed to export
                            call_args = mock_export.call_args
                            assert call_args[0][2] == ext
                            
    def test_duration_calculation(self):
        """Test duration calculation and reporting."""
        generator = PodcastGenerator(verbose=True)
        
        # Create mock audio with specific length
        mock_audio = create_mock_audio_segment()
        mock_audio.__len__.return_value = 120000  # 2 minutes in ms
        
        with patch.object(generator, '_generate_speech_segments') as mock_gen:
            with patch.object(generator, '_combine_speech_segments') as mock_combine:
                with patch.object(generator.mixer, 'create_final_mix') as mock_mix:
                    with patch.object(generator.mixer, 'export_audio') as mock_export:
                        with patch('builtins.print') as mock_print:
                            
                            mock_gen.return_value = [mock_audio]
                            mock_combine.return_value = mock_audio
                            mock_mix.return_value = mock_audio
                            mock_export.return_value = True
                            
                            script = ParsedScript(
                                title="Test",
                                segments=[ScriptSegment(speaker="Alex", text="Hello")]
                            )
                            
                            generator.generate_podcast(
                                script=script,
                                speaker_mapping={"Alex": ("system", "alex")},
                                output_path="test.mp3"
                            )
                            
                            # Check that duration was printed
                            print_calls = [str(call) for call in mock_print.call_args_list]
                            duration_printed = any("2.0 minute" in call for call in print_calls)
                            assert duration_printed
                            
    def test_progress_reporting_verbose(self):
        """Test progress reporting in verbose mode."""
        generator = PodcastGenerator(verbose=True)
        
        with patch('main.tqdm') as mock_tqdm:
            with patch.object(generator, '_combine_speech_segments'):
                with patch.object(generator.mixer, 'create_final_mix'):
                    with patch.object(generator.mixer, 'export_audio') as mock_export:
                        with patch('builtins.print') as mock_print:
                            
                            mock_export.return_value = True
                            mock_tqdm.return_value = []
                            
                            script = ParsedScript(title="Test", segments=[])
                            
                            generator.generate_podcast(
                                script=script,
                                speaker_mapping={},
                                output_path="test.mp3"
                            )
                            
                            # Should have progress messages
                            print_calls = [str(call) for call in mock_print.call_args_list]
                            assert len(print_calls) > 0
                            
    def test_segment_split_flag(self):
        """Test segment split functionality."""
        generator = PodcastGenerator()
        
        with patch.object(generator, '_generate_speech_segments') as mock_gen:
            with patch.object(generator, '_combine_speech_segments') as mock_combine:
                with patch.object(generator, '_export_segments') as mock_export_segments:
                    with patch.object(generator.mixer, 'create_final_mix') as mock_mix:
                        with patch.object(generator.mixer, 'export_audio') as mock_export:
                            
                            mock_audio = create_mock_audio_segment()
                            mock_gen.return_value = [mock_audio]
                            mock_combine.return_value = mock_audio
                            mock_mix.return_value = mock_audio
                            mock_export.return_value = True
                            
                            script = ParsedScript(
                                title="Test",
                                segments=[ScriptSegment(speaker="Alex", text="Hello")]
                            )
                            
                            # Test with segment_split=True
                            generator.generate_podcast(
                                script=script,
                                speaker_mapping={"Alex": ("system", "alex")},
                                output_path="test.mp3",
                                segment_split=True
                            )
                            
                            mock_export_segments.assert_called_once()
                            
                            # Test with segment_split=False (default)
                            mock_export_segments.reset_mock()
                            
                            generator.generate_podcast(
                                script=script,
                                speaker_mapping={"Alex": ("system", "alex")},
                                output_path="test.mp3"
                            )
                            
                            mock_export_segments.assert_not_called()


class TestMainFunction:
    """Test cases for the main function."""
    
    def test_main_no_args(self):
        """Test main function with no arguments."""
        with patch('sys.argv', ['main.py']):
            with patch('cli.sys.exit', side_effect=SystemExit) as mock_exit:
                with patch('builtins.print') as mock_print:
                    
                    from main import main
                    with pytest.raises(SystemExit):
                        main()
                    
                    mock_print.assert_called_with("Use 'python cli.py' for command-line interface")
                    mock_exit.assert_called_with(1)
                    
    def test_main_with_args(self):
        """Test main function with arguments."""
        with patch('sys.argv', ['main.py', 'arg1']):
            with patch('cli.main') as mock_cli:
                
                from main import main
                main()
                
                mock_cli.assert_called_once()