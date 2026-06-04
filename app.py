import os
import sys
import ffmpeg
from faster_whisper import WhisperModel

def extract_audio(video_path, audio_path):
    """
    Uses system FFmpeg to extract audio from video safely.
    Processes via stream to avoid running out of RAM on large files.
    """
    if not os.path.exists(video_path):
        print(f"Error: The video file at '{video_path}' was not found.")
        print("Please ensure you uploaded 'sample_video.mp4' into this directory.")
        sys.exit(1)
        
    print(f"--- Step 1: Extracting audio from {video_path} ---")
    try:
        (
            ffmpeg
            .input(video_path)
            .output(audio_path, acodec='pcm_s16le', ac=1, ar='16k')
            .overwrite_output()
            .run(quiet=True)
        )
        print("Audio extraction successful!")
    except ffmpeg.Error as e:
        print("FFmpeg error occurred:", e.stderr.decode() if e.stderr else str(e))
        sys.exit(1)

def transcribe_audio(audio_path):
    """
    Loads the open-source Faster-Whisper ML model locally 
    and processes the audio track into timestamped text.
    """
    print("\n--- Step 2: Initializing Faster-Whisper AI Model ---")
    # Using 'base' model running on CPU with 8-bit quantization for maximum speed
    model = WhisperModel("base", device="cpu", compute_type="int8")
    
    print("Processing transcription (this might take a moment)...")
    segments, info = model.transcribe(audio_path, beam_size=5)
    
    print(f"Detected language: '{info.language}' with confidence {info.language_probability:.2f}")
    
    print("\n--- Step 3: AI Generation Results ---")
    compiled_segments = []
    for segment in segments:
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s]: {segment.text}")
        compiled_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text
        })
        
    return compiled_segments

if __name__ == "__main__":
    # File targets
    INPUT_VIDEO = "sample_video.mp4"
    TEMP_AUDIO = "extracted_audio.wav"
    
    # Run pipeline
    extract_audio(INPUT_VIDEO, TEMP_AUDIO)
    transcribe_audio(TEMP_AUDIO)
    
    # Clean up disk space
    if os.path.exists(TEMP_AUDIO):
        os.remove(TEMP_AUDIO)
        print("\nTemporary audio file cleaned up. Milestone 1 Complete!")