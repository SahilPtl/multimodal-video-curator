import cv2
import math
from ultralytics import YOLO

def analyze_video_vision(video_path):
    print("\n--- Step 1: Initializing Vision Pipeline ---")
    # This automatically downloads the Nano version of YOLOv8 (extremely fast)
    model = YOLO("yolov8n.pt") 
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if fps == 0:
        print(f"Error: Could not read {video_path}")
        return
        
    print(f"Video loaded. Detected framerate: {fps:.2f} FPS")
    print("Scanning frames for motion and presence (1 frame per second)...")
    
    frame_count = 0
    timestamp = 0
    previous_center = None
    vision_data = []

    # Loop through the video
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break # Video is over
        
        # We only want to process exactly 1 frame per second to save CPU power
        if frame_count % int(fps) == 0:
            
            # Pass the frame to YOLO. 'classes=[0]' tells it to ONLY look for humans.
            results = model(frame, classes=[0], verbose=False) 
            
            motion_score = 0
            person_detected = False
            
            for r in results:
                boxes = r.boxes
                if len(boxes) > 0:
                    person_detected = True
                    # Grab the coordinates of the first human detected
                    box = boxes[0].xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = box
                    
                    # Calculate the center point of the human
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    
                    # If we have a center point from the previous second, calculate the distance moved
                    if previous_center is not None:
                        px, py = previous_center
                        # Using Euclidean distance formula to find motion displacement
                        motion_score = math.dist((cx, cy), (px, py))
                    
                    # Save current center for the next second's math
                    previous_center = (cx, cy)
                else:
                    # No human detected in this frame
                    previous_center = None
                    
            # Normalize the score so it's a small, easy-to-read decimal
            normalized_motion = min(motion_score / 100.0, 1.0)
            
            # Print the result directly to the terminal
            print(f"[Time: {timestamp}s] Person Detected: {person_detected} | Visual Motion Score: {round(normalized_motion, 2)}")
            
            vision_data.append({
                "timestamp": timestamp,
                "person_detected": person_detected,
                "motion_score": round(normalized_motion, 2)
            })
            
            timestamp += 1
            
        frame_count += 1
        
    cap.release()
    print("\nVision analysis complete! Milestone 2 achieved.")
    return vision_data

if __name__ == "__main__":
    INPUT_VIDEO = "sample_video.mp4"
    analyze_video_vision(INPUT_VIDEO)