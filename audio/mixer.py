"""
Audio mixing and mastering for podcast generation.
"""
import os
from typing import Optional, List
from pydub import AudioSegment
from pydub.effects import normalize, compress_dynamic_range


class AudioMixer:
    """Audio mixing and mastering for podcast production."""
    
    def __init__(self):
        self.target_dbfs = -20.0
        self.music_volume_db = -25.0  # Background music volume
        self.fade_duration_ms = 2000
    
    def load_music_file(self, file_path: str) -> Optional[AudioSegment]:
        """Load music file and return AudioSegment."""
        if not file_path or not os.path.exists(file_path):
            return None
        
        try:
            return AudioSegment.from_file(file_path)
        except Exception as e:
            print(f"Error loading music file {file_path}: {e}")
            return None
    
    def prepare_background_music(self, music: AudioSegment, duration_ms: int) -> AudioSegment:
        """Prepare background music for mixing."""
        # Adjust volume
        music = music + self.music_volume_db
        
        # Loop music if needed
        if len(music) < duration_ms:
            loops_needed = (duration_ms // len(music)) + 1
            music = music * loops_needed
        
        # Trim to exact duration
        music = music[:duration_ms]
        
        return music
    
    def add_intro_music(self, speech: AudioSegment, intro_music: Optional[AudioSegment]) -> AudioSegment:
        """Add intro music to the beginning of speech."""
        if not intro_music:
            return speech
        
        # Prepare intro music (fade out at the end)
        intro_duration = min(len(intro_music), 10000)  # Max 10 seconds
        intro = intro_music[:intro_duration]
        intro = intro.fade_out(self.fade_duration_ms)
        intro = intro + self.music_volume_db
        
        # Add speech after intro with crossfade
        result = intro.append(speech, crossfade=self.fade_duration_ms)
        
        return result
    
    def add_outro_music(self, speech: AudioSegment, outro_music: Optional[AudioSegment]) -> AudioSegment:
        """Add outro music to the end of speech."""
        if not outro_music:
            return speech
        
        # Prepare outro music (fade in at the beginning)
        outro_duration = min(len(outro_music), 10000)  # Max 10 seconds
        outro = outro_music[:outro_duration]
        outro = outro.fade_in(self.fade_duration_ms)
        outro = outro + self.music_volume_db
        
        # Add outro after speech with crossfade
        result = speech.append(outro, crossfade=self.fade_duration_ms)
        
        return result
    
    def overlay_background_music(self, speech: AudioSegment, bg_music: Optional[AudioSegment]) -> AudioSegment:
        """Overlay background music under speech."""
        if not bg_music:
            return speech
        
        # Prepare background music
        bg_prepared = self.prepare_background_music(bg_music, len(speech))
        
        # Overlay speech on background music
        result = bg_prepared.overlay(speech)
        
        return result
    
    def master_audio(self, audio: AudioSegment) -> AudioSegment:
        """Apply mastering effects to final audio."""
        # Normalize volume
        audio = normalize(audio, headroom=1.0)
        
        # Apply gentle compression
        try:
            audio = compress_dynamic_range(audio, threshold=-20.0, ratio=2.0)
        except Exception:
            # If compression fails, continue without it
            pass
        
        # Final level adjustment
        if audio.dBFS > self.target_dbfs:
            adjustment = self.target_dbfs - audio.dBFS
            audio = audio.apply_gain(adjustment)
        
        return audio
    
    def create_final_mix(self, 
                        speech: AudioSegment,
                        intro_music: Optional[AudioSegment] = None,
                        outro_music: Optional[AudioSegment] = None,
                        background_music: Optional[AudioSegment] = None) -> AudioSegment:
        """Create final podcast mix with all elements."""
        
        # Start with speech
        result = speech
        
        # Add background music if provided
        if background_music:
            result = self.overlay_background_music(result, background_music)
        
        # Add intro music
        if intro_music:
            result = self.add_intro_music(result, intro_music)
        
        # Add outro music
        if outro_music:
            result = self.add_outro_music(result, outro_music)
        
        # Master the final mix
        result = self.master_audio(result)
        
        return result
    
    def export_audio(self, audio: AudioSegment, output_path: str, format: str = "mp3") -> bool:
        """Export audio to file."""
        try:
            # Export with high quality settings
            if format.lower() == "mp3":
                audio.export(output_path, format="mp3", bitrate="192k", parameters=["-q:a", "0"])
            elif format.lower() == "wav":
                audio.export(output_path, format="wav")
            else:
                audio.export(output_path, format=format)
            
            return True
        except Exception as e:
            print(f"Error exporting audio: {e}")
            return False