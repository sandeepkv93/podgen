"""
Main podcast generation orchestration.
"""
import os
import tempfile
from typing import Dict, Tuple, Optional, List
from tqdm import tqdm
from pydub import AudioSegment

from utils.parser import ParsedScript, ScriptSegment
from tts.factory import TTSFactory
from audio.segments import AudioSegmentManager
from audio.mixer import AudioMixer
from audio.normalize import AudioNormalizer


class PodcastGenerator:
    """Main orchestrator for podcast generation."""
    
    def __init__(self, speed: float = 1.0, pause_scale: float = 1.0, verbose: bool = False):
        self.speed = speed
        self.pause_scale = pause_scale
        self.verbose = verbose
        
        # Initialize components
        self.segment_manager = AudioSegmentManager()
        self.mixer = AudioMixer()
        self.normalizer = AudioNormalizer()
        
        # Adjust pause timings based on scale
        self.segment_manager.default_pause_ms = int(
            self.segment_manager.default_pause_ms * pause_scale
        )
        self.segment_manager.segment_pause_ms = int(
            self.segment_manager.segment_pause_ms * pause_scale
        )
        self.segment_manager.sentence_pause_ms = int(
            self.segment_manager.sentence_pause_ms * pause_scale
        )
    
    def generate_podcast(self, 
                        script: ParsedScript,
                        speaker_mapping: Dict[str, Tuple[str, str]],
                        output_path: str,
                        intro_music: Optional[str] = None,
                        outro_music: Optional[str] = None,
                        background_music: Optional[str] = None,
                        segment_split: bool = False) -> bool:
        """Generate complete podcast from script."""
        
        try:
            if self.verbose:
                print(f"🎙️  Generating podcast with {len(script.segments)} segments...")
            
            # Generate speech segments
            speech_segments = self._generate_speech_segments(script, speaker_mapping)
            
            if not speech_segments:
                print("❌ No speech segments generated")
                return False
            
            # Combine speech segments
            if self.verbose:
                print("🔄 Combining speech segments...")
            
            combined_speech = self._combine_speech_segments(speech_segments, script.segments)
            
            # Load music files
            intro_audio = self.mixer.load_music_file(intro_music) if intro_music else None
            outro_audio = self.mixer.load_music_file(outro_music) if outro_music else None
            bg_audio = self.mixer.load_music_file(background_music) if background_music else None
            
            # Create final mix
            if self.verbose:
                print("🎵 Creating final mix...")
            
            final_audio = self.mixer.create_final_mix(
                speech=combined_speech,
                intro_music=intro_audio,
                outro_music=outro_audio,
                background_music=bg_audio
            )
            
            # Export final audio
            if self.verbose:
                print(f"💾 Exporting to {output_path}...")
            
            output_format = output_path.split('.')[-1].lower()
            success = self.mixer.export_audio(final_audio, output_path, output_format)
            
            if not success:
                print("❌ Failed to export audio")
                return False
            
            # Generate segment splits if requested
            if segment_split:
                self._export_segments(speech_segments, script.segments, output_path)
            
            if self.verbose:
                duration_minutes = len(final_audio) / 1000 / 60
                print(f"✅ Generated {duration_minutes:.1f} minute podcast")
            
            return True
            
        except Exception as e:
            print(f"❌ Error generating podcast: {e}")
            if self.verbose:
                import traceback
                traceback.print_exc()
            return False
    
    def _generate_speech_segments(self, 
                                 script: ParsedScript, 
                                 speaker_mapping: Dict[str, Tuple[str, str]]) -> List[AudioSegment]:
        """Generate TTS audio for each script segment."""
        
        segments = []
        current_speaker = None
        
        # Progress bar for TTS generation
        progress_bar = tqdm(script.segments, desc="Generating speech", 
                          disable=not self.verbose)
        
        for i, segment in enumerate(progress_bar):
            try:
                if self.verbose:
                    progress_bar.set_description(f"Generating {segment.speaker}")
                
                # Get TTS provider and voice for speaker
                provider_name, voice_id = speaker_mapping[segment.speaker]
                provider = TTSFactory.get_provider(provider_name)
                
                # Generate speech
                audio_bytes = provider.synthesize(segment.text, voice_id)
                audio_segment = self.segment_manager.create_audio_segment(
                    audio_bytes, format="mp3" if provider_name == "elevenlabs" else "wav"
                )
                
                # Normalize and adjust speed
                audio_segment = self.normalizer.normalize_rms(audio_segment)
                audio_segment = self.segment_manager.adjust_speed(audio_segment, self.speed)
                
                # Add appropriate pauses
                segment_audio_parts = []
                
                # Add segment transition pause if this is a new segment
                if segment.segment_title and current_speaker is not None:
                    segment_audio_parts.append(self.segment_manager.add_segment_transition())
                
                # Add speaker transition pause
                if current_speaker is not None:
                    pause = self.segment_manager.add_speaker_transition(
                        current_speaker, segment.speaker
                    )
                    segment_audio_parts.append(pause)
                
                # Add the speech
                segment_audio_parts.append(audio_segment)
                
                # Combine parts for this segment
                if segment_audio_parts:
                    combined_segment = self.segment_manager.combine_segments(segment_audio_parts)
                    segments.append(combined_segment)
                
                current_speaker = segment.speaker
                
            except Exception as e:
                print(f"❌ Error generating speech for segment {i+1}: {e}")
                # Add silence as fallback
                fallback_audio = self.segment_manager.add_pause(3000)  # 3 seconds
                segments.append(fallback_audio)
        
        return segments
    
    def _combine_speech_segments(self, 
                               speech_segments: List[AudioSegment],
                               script_segments: List[ScriptSegment]) -> AudioSegment:
        """Combine all speech segments into final audio."""
        
        if not speech_segments:
            return AudioSegment.empty()
        
        # Normalize levels across segments
        normalized_segments = self.normalizer.match_levels(speech_segments)
        
        # Combine all segments
        combined = self.segment_manager.combine_segments(normalized_segments)
        
        # Apply final normalization and prevent clipping
        combined = self.normalizer.prevent_clipping(combined)
        combined = self.normalizer.apply_gentle_compression(combined)
        
        return combined
    
    def _export_segments(self, 
                        speech_segments: List[AudioSegment],
                        script_segments: List[ScriptSegment],
                        output_path: str):
        """Export individual segments as separate files."""
        
        if not speech_segments:
            return
        
        base_path = output_path.rsplit('.', 1)[0]
        extension = output_path.rsplit('.', 1)[1] if '.' in output_path else 'mp3'
        
        current_segment_title = None
        segment_counter = 1
        
        for i, (audio_segment, script_segment) in enumerate(zip(speech_segments, script_segments)):
            # Determine segment filename
            if script_segment.segment_title and script_segment.segment_title != current_segment_title:
                current_segment_title = script_segment.segment_title
                segment_counter = 1
                # Clean segment title for filename
                clean_title = "".join(c for c in current_segment_title if c.isalnum() or c in (' ', '-', '_')).strip()
                clean_title = clean_title.replace(' ', '_')
                segment_filename = f"{base_path}_segment_{clean_title}.{extension}"
            else:
                segment_filename = f"{base_path}_segment_{segment_counter:02d}.{extension}"
                segment_counter += 1
            
            # Export segment
            try:
                self.mixer.export_audio(audio_segment, segment_filename, extension)
                if self.verbose:
                    print(f"📁 Exported segment: {segment_filename}")
            except Exception as e:
                print(f"❌ Error exporting segment {i+1}: {e}")


def main():
    """Main entry point when run directly."""
    import sys
    if len(sys.argv) < 2:
        print("Use 'python cli.py' for command-line interface")
        sys.exit(1)
    
    # Run CLI
    from cli import main as cli_main
    cli_main()


if __name__ == '__main__':
    main()