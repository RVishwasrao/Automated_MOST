import cv2
import mediapipe as mp
import numpy as np
import csv
import time

# --- CONFIGURATION ---
VIDEO_SOURCE = 0 
OUTPUT_FILE = 'most_session_log.csv'

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def calculate_distance(point1, point2):
    return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    
    # --- SETUP CSV LOGGING ---
    # Create the file and write the header row
    f = open(OUTPUT_FILE, 'w', newline='')
    writer = csv.writer(f)
    writer.writerow(['Timestamp', 'Action_Type', 'MOST_Parameter', 'Value_Metric', 'Duration'])
    
    start_time = time.time()
    
    # State Tracking Variables
    current_action = "Resting"
    last_action = "Resting"
    action_start_time = time.time()

    with mp_holistic.Holistic(
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5) as holistic:
        
        print(f"Recording started. Log file: {OUTPUT_FILE}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            try:
                # --- METRIC CALCULATION ---
                pose_lm = results.pose_landmarks.landmark
                shoulder = pose_lm[mp_holistic.PoseLandmark.RIGHT_SHOULDER.value]
                wrist = pose_lm[mp_holistic.PoseLandmark.RIGHT_WRIST.value]
                reach_dist = calculate_distance(shoulder, wrist)
                
                grasp_status = False
                if results.right_hand_landmarks:
                    hand_lm = results.right_hand_landmarks.landmark
                    thumb = hand_lm[4]
                    index = hand_lm[8]
                    if calculate_distance(thumb, index) < 0.05:
                        grasp_status = True

                # --- DECISION LOGIC (The "Brain") ---
                # Determine the dominant action for this frame
                frame_action = "Resting"
                most_code = "A0"
                metric = 0.0
                
                # Hierarchy: Grasp overrides Reach (usually)
                if grasp_status:
                    frame_action = "GRASP"
                    most_code = "G1"
                    metric = calculate_distance(thumb, index)
                    # Visual: Yellow Dot
                    h, w, c = image.shape
                    cx, cy = int(index.x * w), int(index.y * h)
                    cv2.circle(image, (cx, cy), 15, (0, 255, 255), cv2.FILLED)
                    
                elif reach_dist > 0.45:
                    frame_action = "REACH"
                    most_code = "A1" # Simplified
                    metric = reach_dist
                
                # --- LOGGING ENGINE ---
                # If the action has CHANGED, we log the PREVIOUS action
                if frame_action != last_action:
                    # Calculate how long the PREVIOUS action lasted
                    duration = time.time() - action_start_time
                    
                    # Don't log tiny flickers (noise < 0.2 seconds)
                    if duration > 0.2:
                        timestamp = time.strftime("%H:%M:%S", time.localtime())
                        
                        # Map internal names to MOST codes for the CSV
                        code_log = "A0"
                        if last_action == "REACH": code_log = "A1"
                        if last_action == "GRASP": code_log = "G1"
                        
                        print(f"Logged: {last_action} ({duration:.2f}s)")
                        writer.writerow([timestamp, last_action, code_log, f"{metric:.2f}", f"{duration:.2f}"])
                    
                    # Reset timer for the NEW action
                    last_action = frame_action
                    action_start_time = time.time()

                # Display Status
                cv2.putText(image, f"Status: {frame_action}", (30, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            except Exception:
                pass 

            # Draw Skeleton
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            
            cv2.imshow('MOST Data Recorder', image)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    # Cleanup
    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Session saved.")

if __name__ == "__main__":
    main()