import os
import pandas as pd
from moviepy.video.io.VideoFileClip import VideoFileClip
from app import extract_audio, transcribe_audio
from vision import analyze_video_vision

def calculate_nlp_score(text, duration):
    words = len(text.split())
    words_per_second = words / duration if duration > 0 else 0
    return round(min(words_per_second / 3.0, 1.0), 2)

def cut_video_segments(video_path, df_top_clips, output_dir="output_clips"):
    """
    Takes the top timestamp segments and uses MoviePy to slice 
    and save them as individual short video files.
    """
    print(f"\n--- Step 5: Rendering High-Engagement Sub-Clips ---")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: '{output_dir}/'")
        
    # Open the core video asset
    parent_video = VideoFileClip(video_path)
    
    # We will cut the top 2 clips for this test run
    for index, row in df_top_clips.head(2).iterrows():
        start_time = row["Start"]
        end_time = row["End"]
        clip_text = row["Text"][:30] + "..." # Truncate for file naming
        
        print(f"Slicing clip {index+1}: [{start_time}s -> {end_time}s]...")
        
        # Sub-clip extraction
        sub_clip = parent_video.subclipped(start_time, end_time)
        
        # Build clean output path
        output_filename = f"clip_{index+1}_time_{int(start_time)}.mp4"
        output_path = os.path.join(output_dir, output_filename)
        
        # Write file to disk safely
        sub_clip.write_videofile(
            output_path, 
            codec="libx264", 
            audio_codec="aac",
            logger=None # Suppress massive internal moviepy terminal clutter
        )
        print(f"✅ Successfully exported: {output_path}")
        
    parent_video.close()
    print("\n🎉 ALL RENDERING TASKS COMPLETE!")

def run_ensemble_engine(video_path):
    print("\n=========================================")
    print("🚀 INITIATING MULTIMODAL AI PIPELINE 🚀")
    print("=========================================\n")
    
    audio_path = "temp_audio.wav"
    
    # Run pipelines
    extract_audio(video_path, audio_path)
    audio_data = transcribe_audio(audio_path)
    vision_data = analyze_video_vision(video_path)
    
    print("\n--- Step 4: Data Alignment & Scoring Engine ---")
    df_vision = pd.DataFrame(vision_data)
    final_clips = []
    
    for segment in audio_data:
        start = segment["start"]
        end = segment["end"]
        duration = end - start
        
        nlp_score = calculate_nlp_score(segment["text"], duration)
        matching_frames = df_vision[(df_vision["timestamp"] >= start) & (df_vision["timestamp"] <= end)]
        vision_score = round(matching_frames["motion_score"].mean(), 2) if not matching_frames.empty else 0.0
        
        # Combined custom scoring math
        final_score = round((nlp_score * 0.6) + (vision_score * 0.4), 2)
        
        final_clips.append({
            "Start": round(start, 2),
            "End": round(end, 2),
            "Text": segment["text"].strip(),
            "NLP_Score": nlp_score,
            "Vision_Score": vision_score,
            "FINAL_SCORE": final_score
        })
        
    df_results = pd.DataFrame(final_clips).sort_values(by="FINAL_SCORE", ascending=False)
    
    print("\n🎯 TOP CLIPS DETECTED 🎯")
    print(df_results.head(3).to_string(index=False))
    
    # Trigger clip generation using MoviePy
    cut_video_segments(video_path, df_results)
    
    # Final cleanup of audio asset
    if os.path.exists(audio_path):
        os.remove(audio_path)

if __name__ == "__main__":
    INPUT_VIDEO = "sample_video.mp4"
    run_ensemble_engine(INPUT_VIDEO)