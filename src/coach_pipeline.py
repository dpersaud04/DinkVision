import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import time

print("Coach CV - Booting Modern Tasks API...")

# 1. Automatically download the AI model if you don't have it yet
model_path = 'pose_landmarker_lite.task'
if not os.path.exists(model_path):
    print("Downloading Google's Pose Landmarker Lite model. This only happens once...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download complete!")

# 2. Initialize the Modern Pose Landmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    output_segmentation_masks=False)

landmarker = vision.PoseLandmarker.create_from_options(options)

# 3. Initialize Camera (Change 0 to 1 if it opens your laptop webcam instead of the USB camera)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60) 

# Drop resolution to 720p or 480p to reduce CPU decoding load
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
pTime = 0
last_timestamp_ms = 0

print("Pipeline Live. Step onto the court. Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame. Check camera connection.")
        break

    # MediaPipe Tasks require a specific Image format
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB, 
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )
    
    # Calculate a strictly increasing timestamp for the video stream
    current_timestamp_ms = time.time_ns() // 1_000_000
    if current_timestamp_ms <= last_timestamp_ms:
        current_timestamp_ms = last_timestamp_ms + 1
    last_timestamp_ms = current_timestamp_ms
    
    # Run the AI detection
    detection_result = landmarker.detect_for_video(mp_image, current_timestamp_ms)

    # Manually draw the skeletal landmarks (Bypassing mp.solutions completely)
    if detection_result.pose_landmarks:
        for pose_landmarks in detection_result.pose_landmarks:
            for landmark in pose_landmarks:
                # Convert normalized coordinates to pixel coordinates
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                
                # Draw a green dot on every detected joint
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    # Calculate and Display FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime

    cv2.putText(frame, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

    # Show the video feed
    cv2.imshow("Coach CV - Modern Architecture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()