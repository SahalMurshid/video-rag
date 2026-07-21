import os
import ffmpeg
import whisper

class AudioTranscriber:
    def __init__(self, model_size: str = "base"):
        """
        Loads local Whisper model onto CUDA.
        'base' (~140MB) or 'small' (~460MB) provides rapid inference with minimal VRAM overhead.
        """
        print(f"Loading local Whisper ({model_size}) model onto CUDA...")
        self.model = whisper.load_model(model_size, device="cuda")
        print("Whisper model active.")

    def extract_audio(self, video_path: str, output_audio_path: str = "temp_audio.wav") -> str:
        """
        Rips raw audio from a video file using FFmpeg.
        """
        if os.path.exists(output_audio_path):
            os.remove(output_audio_path)
            
        try:
            (
                ffmpeg
                .input(video_path)
                .output(output_audio_path, ac=1, ar='16000') # 16kHz mono audio optimized for Whisper
                .overwrite_output()
                .run(quiet=True)
            )
            return output_audio_path
        except ffmpeg.Error as e:
            print(f"FFmpeg error: {e}")
            return None

    def transcribe_video(self, video_path: str) -> list:
        """
        Extracts audio and returns timestamped transcript segments.
        Handles missing audio tracks or missing FFmpeg gracefully.
        """
        try:
            audio_file = self.extract_audio(video_path)
            if not audio_file or not os.path.exists(audio_file):
                print("No audio track found or extraction skipped.")
                return []

            # Run local Whisper inference
            result = self.model.transcribe(audio_file)
            
            # Cleanup temporary wav file
            if os.path.exists(audio_file):
                os.remove(audio_file)

            segments = []
            for seg in result.get("segments", []):
                segments.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip()
                })

            return segments

        except FileNotFoundError:
            print("FFmpeg binary not found in PATH by Python subprocess. Skipping audio transcription.")
            return []
        except Exception as e:
            print(f"Audio processing warning: {e}")
            return []