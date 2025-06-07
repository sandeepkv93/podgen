"""Tests for the command-line interface."""
import pytest
from pathlib import Path
from unittest.mock import patch, Mock, MagicMock
from click.testing import CliRunner
from cli import main, show_available_voices, export_script_json
from utils.parser import ParsedScript, ScriptSegment


class TestCLI:
    """Test cases for CLI functionality."""
    
    def setup_method(self):
        """Set up test environment."""
        self.runner = CliRunner()
        
    def test_cli_help(self):
        """Test CLI help output."""
        result = self.runner.invoke(main, ['--help'])
        
        assert result.exit_code == 0
        assert "Generate podcast audio from script file" in result.output
        assert "--script" in result.output
        assert "--out" in result.output
        assert "--speaker-map" in result.output
        
    def test_cli_preview_voices(self):
        """Test preview voices functionality."""
        with patch('cli.show_available_voices') as mock_show:
            result = self.runner.invoke(main, ['--preview-voices'])
            
            assert result.exit_code == 0
            mock_show.assert_called_once()
            
    def test_cli_missing_required_args(self):
        """Test CLI with missing required arguments."""
        # Missing both script and out
        result = self.runner.invoke(main, [])
        
        assert result.exit_code == 1
        assert "Error: --script/-s is required" in result.output
        
        # Missing out argument
        result = self.runner.invoke(main, ['--script', 'test.txt'])
        
        assert result.exit_code == 1
        assert "Error: --out/-o is required" in result.output
        
    def test_cli_nonexistent_script_file(self):
        """Test CLI with non-existent script file."""
        result = self.runner.invoke(main, [
            '--script', 'nonexistent.txt',
            '--out', 'output.mp3'
        ])
        
        assert result.exit_code == 1
        assert "Script file 'nonexistent.txt' not found" in result.output
        
    def test_cli_nonexistent_music_files(self, sample_script_file: Path, temp_dir: Path):
        """Test CLI with non-existent music files."""
        output_file = temp_dir / "output.mp3"
        
        # Test intro music
        result = self.runner.invoke(main, [
            '--script', str(sample_script_file),
            '--out', str(output_file),
            '--intro-music', 'nonexistent_intro.mp3'
        ])
        
        assert result.exit_code == 1
        assert "Intro music file 'nonexistent_intro.mp3' not found" in result.output
        
        # Test outro music
        result = self.runner.invoke(main, [
            '--script', str(sample_script_file),
            '--out', str(output_file),
            '--outro-music', 'nonexistent_outro.mp3'
        ])
        
        assert result.exit_code == 1
        assert "Outro music file 'nonexistent_outro.mp3' not found" in result.output
        
        # Test background music
        result = self.runner.invoke(main, [
            '--script', str(sample_script_file),
            '--out', str(output_file),
            '--background-music', 'nonexistent_bg.mp3'
        ])
        
        assert result.exit_code == 1
        assert "Background music file 'nonexistent_bg.mp3' not found" in result.output
        
    @patch('cli.ScriptParser')
    def test_cli_script_parsing_error(self, mock_parser_class, sample_script_file: Path, temp_dir: Path):
        """Test CLI handles script parsing errors."""
        mock_parser = Mock()
        mock_parser.parse_file.side_effect = Exception("Parse error")
        mock_parser_class.return_value = mock_parser
        
        output_file = temp_dir / "output.mp3"
        
        result = self.runner.invoke(main, [
            '--script', str(sample_script_file),
            '--out', str(output_file),
            '--verbose'
        ])
        
        assert result.exit_code == 1
        assert "Error parsing script: Parse error" in result.output
        
    @patch('main.PodcastGenerator')
    @patch('cli.ScriptParser')
    def test_cli_successful_generation(self, mock_parser_class, mock_generator_class, 
                                     sample_script_file: Path, temp_dir: Path):
        """Test successful podcast generation."""
        # Mock parser
        mock_parser = Mock()
        mock_script = ParsedScript(
            title="Test Episode",
            intro_music=None,
            outro_music=None,
            segments=[ScriptSegment(speaker="Alex", text="Hello world")]
        )
        mock_parser.parse_file.return_value = mock_script
        mock_parser.get_speakers.return_value = ["Alex"]
        mock_parser.validate_speaker_mapping.return_value = []
        mock_parser_class.return_value = mock_parser
        
        # Mock generator
        mock_generator = Mock()
        mock_generator.generate_podcast.return_value = True
        mock_generator_class.return_value = mock_generator
        
        output_file = temp_dir / "output.mp3"
        
        result = self.runner.invoke(main, [
            '--script', str(sample_script_file),
            '--out', str(output_file),
            '--verbose'
        ])
        
        assert result.exit_code == 0
        assert "Parsing script..." in result.output
        assert "Podcast generated successfully" in result.output
        
    @patch('main.PodcastGenerator')
    @patch('cli.ScriptParser')
    def test_cli_generation_failure(self, mock_parser_class, mock_generator_class,
                                  sample_script_file: Path, temp_dir: Path):
        """Test podcast generation failure."""
        # Mock parser
        mock_parser = Mock()
        mock_script = ParsedScript(
            title="Test Episode",
            intro_music=None,
            outro_music=None,
            segments=[ScriptSegment(speaker="Alex", text="Hello world")]
        )
        mock_parser.parse_file.return_value = mock_script
        mock_parser.get_speakers.return_value = ["Alex"]
        mock_parser.validate_speaker_mapping.return_value = []
        mock_parser_class.return_value = mock_parser
        
        # Mock generator to fail
        mock_generator = Mock()
        mock_generator.generate_podcast.return_value = False
        mock_generator_class.return_value = mock_generator
        
        output_file = temp_dir / "output.mp3"
        
        result = self.runner.invoke(main, [
            '--script', str(sample_script_file),
            '--out', str(output_file)
        ])
        
        assert result.exit_code == 1
        assert "Failed to generate podcast" in result.output
        
    @patch('cli.Config')
    @patch('cli.ScriptParser')
    def test_cli_speaker_mapping(self, mock_parser_class, mock_config_class,
                               sample_script_file: Path, temp_dir: Path):
        """Test CLI speaker mapping functionality."""
        # Mock config
        mock_config = Mock()
        mock_config.parse_speaker_mapping.return_value = {
            "Alex": ("system", "alex"),
            "Ben": ("bark", "man_1")
        }
        mock_config.get_default_voices.return_value = {}
        mock_config_class.return_value = mock_config
        
        # Mock parser
        mock_parser = Mock()
        mock_script = ParsedScript(
            title="Test Episode",
            intro_music=None,
            outro_music=None,
            segments=[
                ScriptSegment(speaker="Alex", text="Hello"),
                ScriptSegment(speaker="Ben", text="Hi there")
            ]
        )
        mock_parser.parse_file.return_value = mock_script
        mock_parser.get_speakers.return_value = ["Alex", "Ben"]
        mock_parser.validate_speaker_mapping.return_value = []
        mock_parser_class.return_value = mock_parser
        
        with patch('main.PodcastGenerator') as mock_generator_class:
            mock_generator = Mock()
            mock_generator.generate_podcast.return_value = True
            mock_generator_class.return_value = mock_generator
            
            output_file = temp_dir / "output.mp3"
            
            result = self.runner.invoke(main, [
                '--script', str(sample_script_file),
                '--out', str(output_file),
                '--speaker-map', 'Alex=system:alex,Ben=bark:man_1'
            ])
            
            assert result.exit_code == 0
            mock_config.parse_speaker_mapping.assert_called_with('Alex=system:alex,Ben=bark:man_1')
            
    @patch('cli.ScriptParser')
    def test_cli_missing_speaker_mapping(self, mock_parser_class,
                                       sample_script_file: Path, temp_dir: Path):
        """Test CLI with missing speaker mapping."""
        # Mock parser
        mock_parser = Mock()
        mock_script = ParsedScript(
            title="Test Episode",
            intro_music=None,
            outro_music=None,
            segments=[ScriptSegment(speaker="Unknown", text="Hello")]
        )
        mock_parser.parse_file.return_value = mock_script
        mock_parser.get_speakers.return_value = ["Unknown"]
        mock_parser.validate_speaker_mapping.return_value = ["Unknown"]
        mock_parser_class.return_value = mock_parser
        
        with patch('cli.Config') as mock_config_class:
            mock_config = Mock()
            mock_config.parse_speaker_mapping.return_value = {}
            mock_config.get_default_voices.return_value = {}
            mock_config_class.return_value = mock_config
            
            output_file = temp_dir / "output.mp3"
            
            result = self.runner.invoke(main, [
                '--script', str(sample_script_file),
                '--out', str(output_file)
            ])
            
            assert result.exit_code == 1
            assert "No voice mapping found for speakers: Unknown" in result.output
            
    def test_cli_export_json(self, sample_script_file: Path, temp_dir: Path):
        """Test CLI JSON export functionality."""
        with patch('cli.ScriptParser') as mock_parser_class:
            mock_parser = Mock()
            mock_script = ParsedScript(
                title="Test Episode",
                intro_music=None,
                outro_music=None,
                segments=[ScriptSegment(speaker="Alex", text="Hello")]
            )
            mock_parser.parse_file.return_value = mock_script
            mock_parser.get_speakers.return_value = ["Alex"]
            mock_parser.validate_speaker_mapping.return_value = []
            mock_parser_class.return_value = mock_parser
            
            with patch('cli.export_script_json') as mock_export:
                with patch('main.PodcastGenerator') as mock_generator_class:
                    mock_generator = Mock()
                    mock_generator.generate_podcast.return_value = True
                    mock_generator_class.return_value = mock_generator
                    
                    output_file = temp_dir / "output.mp3"
                    json_file = temp_dir / "script.json"
                    
                    result = self.runner.invoke(main, [
                        '--script', str(sample_script_file),
                        '--out', str(output_file),
                        '--export-json', str(json_file),
                        '--verbose'
                    ])
                    
                    assert result.exit_code == 0
                    mock_export.assert_called_once_with(mock_script, str(json_file))
                    assert f"Script exported to {json_file}" in result.output
                    
    def test_cli_all_options(self, sample_script_file: Path, sample_audio_file: Path, temp_dir: Path):
        """Test CLI with all options provided."""
        with patch('cli.ScriptParser') as mock_parser_class:
            with patch('main.PodcastGenerator') as mock_generator_class:
                with patch('cli.Config') as mock_config_class:
                    # Setup mocks
                    mock_parser = Mock()
                    mock_script = ParsedScript(
                        title="Test Episode",
                        intro_music=None,
                        outro_music=None,
                        segments=[ScriptSegment(speaker="Alex", text="Hello")]
                    )
                    mock_parser.parse_file.return_value = mock_script
                    mock_parser.get_speakers.return_value = ["Alex"]
                    mock_parser.validate_speaker_mapping.return_value = []
                    mock_parser_class.return_value = mock_parser
                    
                    mock_config = Mock()
                    mock_config.parse_speaker_mapping.return_value = {"Alex": ("system", "alex")}
                    mock_config.get_default_voices.return_value = {}
                    mock_config_class.return_value = mock_config
                    
                    mock_generator = Mock()
                    mock_generator.generate_podcast.return_value = True
                    mock_generator_class.return_value = mock_generator
                    
                    output_file = temp_dir / "output.mp3"
                    
                    result = self.runner.invoke(main, [
                        '--script', str(sample_script_file),
                        '--out', str(output_file),
                        '--speaker-map', 'Alex=system:alex',
                        '--intro-music', str(sample_audio_file),
                        '--outro-music', str(sample_audio_file),
                        '--background-music', str(sample_audio_file),
                        '--segment-split',
                        '--speed', '1.2',
                        '--pause-scale', '0.8',
                        '--verbose'
                    ])
                    
                    assert result.exit_code == 0
                    
                    # Verify generator was called with correct parameters
                    mock_generator_class.assert_called_once_with(
                        speed=1.2,
                        pause_scale=0.8,
                        verbose=True
                    )


class TestShowAvailableVoices:
    """Test cases for show_available_voices function."""
    pass


class TestExportScriptJson:
    """Test cases for export_script_json function."""
    
    def test_export_script_json(self, temp_dir: Path):
        """Test exporting script to JSON."""
        script = ParsedScript(
            title="Test Episode",
            intro_music="intro.mp3",
            outro_music="outro.mp3",
            segments=[
                ScriptSegment(speaker="Alex", text="Hello world", segment_title="Intro"),
                ScriptSegment(speaker="Ben", text="Hi there")
            ]
        )
        
        json_file = temp_dir / "export.json"
        export_script_json(script, str(json_file))
        
        assert json_file.exists()
        
        # Read and verify JSON content
        import json
        with open(json_file, 'r') as f:
            data = json.load(f)
            
        assert data['title'] == "Test Episode"
        assert data['intro_music'] == "intro.mp3"
        assert data['outro_music'] == "outro.mp3"
        assert len(data['segments']) == 2
        assert data['segments'][0]['speaker'] == "Alex"
        assert data['segments'][0]['text'] == "Hello world"
        
    def test_export_script_json_unicode(self, temp_dir: Path):
        """Test exporting script with unicode characters."""
        script = ParsedScript(
            title="Test Episode with émojis 🎙️",
            intro_music=None,
            outro_music=None,
            segments=[
                ScriptSegment(speaker="Café", text="Bonjour! Naïve résumé.")
            ]
        )
        
        json_file = temp_dir / "unicode_export.json"
        export_script_json(script, str(json_file))
        
        assert json_file.exists()
        
        # Read and verify unicode is preserved
        import json
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        assert "émojis 🎙️" in data['title']
        assert data['segments'][0]['speaker'] == "Café"
        assert "Naïve résumé" in data['segments'][0]['text']