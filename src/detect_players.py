from ultralytics import RTDETR
import cv2
import time

# Load the model
model = RTDETR('rtdetr-l.pt') 

# Initialize Camera
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# 2. THE LIMITER OVERRIDE: Force MJPEG Compression
# This compresses the video so the USB cable can handle 60+ FPS
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

# 3. Set the Resolution and FPS
# Now that we are compressed, we can demand high speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)

print("Optimized Detection engine active. Press 'q' to quit.")

pTime = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # THE FIX: Added imgsz=640, half=True, and stream=True
    # stream=True makes results a generator, so we use a for loop
    results = model.predict(frame, classes=0, conf=0.5, device=0, imgsz=640, half=True, stream=True, verbose=False)

    for r in results:
        annotated_frame = r.plot()
        
        # Calculate and Display FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        
        cv2.putText(annotated_frame, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

        # Display
        cv2.imshow("DinkVision - Player Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()