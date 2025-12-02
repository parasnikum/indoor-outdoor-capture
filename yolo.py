from ultralytics import YOLO
import cv2
import pyttsx3
import time
import threading

MODEL_PATH = "yolov8n.pt"
# CAMERA_URL = "http://192.168.1.2:8080/video"
CAMERA_URL = "http://10.172.56.247:8080/video"
DISPLAY_SCALE = 0.7   
DISTANCE_THRESHOLD_METERS = 5.0
FOCAL_LENGTH = 700
KNOWN_OBJECT_WIDTH = 0.5
SPEAK_COOLDOWN = 3  
CONFIDENCE_THRESHOLD = 0.5
# -------------------------------------------- #

model = YOLO(MODEL_PATH)

engine = pyttsx3.init()
engine.setProperty("rate", 180)
last_spoken = {}

# Capture stream
cap = cv2.VideoCapture("street_video.mp4")
# cap = cv2.VideoCapture(CAMERA_URL)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------- UTILITIES ---------- #
def speak_async(text):
    """Run text-to-speech in a background thread."""
    threading.Thread(target=lambda: _speak(text), daemon=True).start()

def _speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except RuntimeError:
        pass 

def estimate_distance(bbox_width_pixels):
    """Approximate distance based on bounding box width."""
    if bbox_width_pixels == 0:
        return None
    return round((KNOWN_OBJECT_WIDTH * FOCAL_LENGTH) / bbox_width_pixels, 2)

def get_direction(x_center, frame_width):
    """Return left / center / right based on object position."""
    third = frame_width / 3
    if x_center < third:
        return "left"
    elif x_center > 2 * third:
        return "right"
    else:
        return "center"

# ---------- MAIN LOOP ---------- #
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame.")
        break

    small_frame = cv2.resize(frame, (1280, 720))
    results = model.predict(small_frame, imgsz=480, conf=CONFIDENCE_THRESHOLD, verbose=False)
    annotated_frame = results[0].plot()

    now = time.time()
    frame_height, frame_width = small_frame.shape[:2]

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        if conf < CONFIDENCE_THRESHOLD:
            continue

        label = model.names[cls_id]
        xyxy = box.xyxy[0].tolist()  
        width = xyxy[2] - xyxy[0]
        x_center = (xyxy[0] + xyxy[2]) / 2
        distance = estimate_distance(width)
        direction = get_direction(x_center, frame_width)

        cv2.putText(
            annotated_frame,
            f"{label} {distance}m    {direction}",
            (int(xyxy[0]), int(xyxy[1]) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        if distance and distance <= DISTANCE_THRESHOLD_METERS:
            if label not in last_spoken or (now - last_spoken[label]) > SPEAK_COOLDOWN:
                print(f"🗣️ {label} within {distance}m on your {direction}")
                if direction == "center":
                    speak_async(f"{label} ahead within one meter")
                else:
                    speak_async(f"{label} ahead on your {direction} within one meter")
                last_spoken[label] = now

    h, w = annotated_frame.shape[:2]
    resized = cv2.resize(
        annotated_frame, (int(w * DISPLAY_SCALE), int(h * DISPLAY_SCALE))
    )

    cv2.imshow("Smart Object Detection with Direction", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
