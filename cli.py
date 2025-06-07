"""
Command-line interface for podcast generator.
"""
import os
import sys
import click
from typing import Dict, Optional
from utils.config import Config
from utils.parser import ScriptParser
from tts.factory import TTSFactory


@click.command()
@click.option('--script', '-s', help='Path to the podcast script file')
@click.option('--out', '-o', help='Path to output audio file')
@click.option('--speaker-map', '-m', help='Speaker to voice mapping (e.g. "Alex=coqui:en_us_001,Ben=bark:announcer")')
@click.option('--intro-music', help='Path to intro music file (mp3/wav)')
@click.option('--outro-music', help='Path to outro music file (mp3/wav)')
@click.option('--background-music', help='Path to background music file (mp3/wav)')
@click.option('--segment-split', is_flag=True, help='Generate separate files for each segment')
@click.option('--speed', type=float, default=1.0, help='Speech rate adjustment (1.0 = normal)')
@click.option('--pause-scale', type=float, default=1.0, help='Scale pause durations')
@click.option('--preview-voices', is_flag=True, help='Preview available voices for each provider')
@click.option('--export-json', help='Export parsed script as JSON')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def main(script: Optional[str], out: Optional[str], speaker_map: Optional[str], intro_music: Optional[str], 
         outro_music: Optional[str], background_music: Optional[str], segment_split: bool,
         speed: float, pause_scale: float, preview_voices: bool, export_json: Optional[str],
         verbose: bool):
    """
    Generate podcast audio from script file.
    
    Examples:
        podgen -s script.txt -o podcast.mp3 -m "Alex=coqui:en_us_001,Ben=bark:announcer"
        podgen -s script.txt -o podcast.wav --intro-music intro.mp3 --outro-music outro.mp3
    """
    
    if preview_voices:
        show_available_voices()
        return
    
    # Check required arguments for generation
    if not script:
        click.echo("Error: --script/-s is required", err=True)
        sys.exit(1)
    
    if not out:
        click.echo("Error: --out/-o is required", err=True)
        sys.exit(1)
    
    # Initialize configuration
    config = Config()
    
    # Validate required parameters
    if not script:
        click.echo("Error: --script/-s is required", err=True)
        sys.exit(1)
        
    if not out:
        click.echo("Error: --out/-o is required", err=True)
        sys.exit(1)
    
    # Validate input files
    if script and not os.path.exists(script):
        click.echo(f"Error: Script file '{script}' not found", err=True)
        sys.exit(1)
    
    if intro_music and not os.path.exists(intro_music):
        click.echo(f"Error: Intro music file '{intro_music}' not found", err=True)
        sys.exit(1)
    
    if outro_music and not os.path.exists(outro_music):
        click.echo(f"Error: Outro music file '{outro_music}' not found", err=True)
        sys.exit(1)
    
    if background_music and not os.path.exists(background_music):
        click.echo(f"Error: Background music file '{background_music}' not found", err=True)
        sys.exit(1)
    
    # Parse script
    if verbose:
        click.echo("Parsing script...")
    
    parser = ScriptParser()
    try:
        parsed_script = parser.parse_file(script)
    except Exception as e:
        click.echo(f"Error parsing script: {e}", err=True)
        sys.exit(1)
    
    # Export JSON if requested
    if export_json:
        export_script_json(parsed_script, export_json)
        if verbose:
            click.echo(f"Script exported to {export_json}")
    
    # Parse speaker mapping
    speaker_mapping = config.parse_speaker_mapping(speaker_map or "")
    
    # Add default voices for missing speakers
    speakers = parser.get_speakers(parsed_script)
    default_voices = config.get_default_voices()
    
    for speaker in speakers:
        if speaker not in speaker_mapping:
            if speaker in default_voices:
                speaker_mapping[speaker] = default_voices[speaker]
            else:
                # Use System TTS as free, natural fallback
                speaker_mapping[speaker] = ('system', 'alex')
                if verbose:
                    click.echo(f"Using default voice for {speaker}: system:alex")
    
    # Validate speaker mappings
    missing_speakers = parser.validate_speaker_mapping(parsed_script, speaker_mapping)
    if missing_speakers:
        click.echo(f"Error: No voice mapping found for speakers: {', '.join(missing_speakers)}", err=True)
        click.echo("Use --speaker-map to specify voices for all speakers", err=True)
        sys.exit(1)
    
    # Import and run main generation logic
    try:
        from main import PodcastGenerator
        
        generator = PodcastGenerator(
            speed=speed,
            pause_scale=pause_scale,
            verbose=verbose
        )
        
        success = generator.generate_podcast(
            script=parsed_script,
            speaker_mapping=speaker_mapping,
            output_path=out,
            intro_music=intro_music,
            outro_music=outro_music,
            background_music=background_music,
            segment_split=segment_split
        )
        
        if success:
            click.echo(f"✅ Podcast generated successfully: {out}")
        else:
            click.echo("❌ Failed to generate podcast", err=True)
            sys.exit(1)
            
    except ImportError as e:
        click.echo(f"Error importing generator: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error generating podcast: {e}", err=True)
        sys.exit(1)


def show_available_voices():
    """Show available voices for each TTS provider."""
    click.echo("Available TTS Providers and Voices:\n")
    
    providers = TTSFactory.get_available_providers()
    
    for provider_name, is_available in providers.items():
        status = "✅" if is_available else "❌"
        click.echo(f"{status} {provider_name.title()}")
        
        if is_available:
            try:
                provider = TTSFactory.get_provider(provider_name)
                voices = provider.get_available_voices()
                for voice in voices[:10]:  # Show first 10 voices
                    click.echo(f"   - {voice}")
                if len(voices) > 10:
                    click.echo(f"   ... and {len(voices) - 10} more")
            except Exception as e:
                click.echo(f"   Error getting voices: {e}")
        else:
            if provider_name == 'elevenlabs':
                click.echo("   Set ELEVENLABS_API_KEY environment variable")
            else:
                click.echo(f"   Install {provider_name} dependencies")
        
        click.echo()


def export_script_json(parsed_script, output_path: str):
    """Export parsed script to JSON format."""
    import json
    from dataclasses import asdict
    
    # Convert to dict and handle dataclasses
    script_dict = asdict(parsed_script)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(script_dict, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()