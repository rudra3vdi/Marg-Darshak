# Code for object detection and guidance system
#
# Usage:
#   python "ProjectCode(Laptop).py"                                  # uses DEFAULT_STREAM_URL
#   python "ProjectCode(Laptop).py" http://<pi-ip>:5000/video_feed   # custom Pi stream
#   python "ProjectCode(Laptop).py" 0                                # local webcam (for testing)
#
# The stream URL can also be set with the MARG_STREAM_URL environment variable.
# Press 'q' (or 'f') in the video window to quit.
import os
import queue
import sys
import threading
import time

import cv2
import pyttsx3
from ultralytics import YOLO

# Default video stream served by ProjectCode(RaspberryPi).py
DEFAULT_STREAM_URL = "http://192.168.137.237:5000/video_feed"

# Objects to announce and their approximate real-world heights (in meters).
# Only classes known to the stock YOLOv8 (COCO) model can be detected here.
# Stairs, potholes and speed bumps are not COCO classes; detecting them needs a
# custom-trained model (add them back here once such a model is used).
objects_to_announce = {
    'person': 1.7,
    'car': 1.5,
    'bus': 3.0,
    'truck': 3.0,
    'motorcycle': 1.1,
    'bicycle': 1.0,
    'dog': 0.5,
    'chair': 0.9,
    'bench': 0.8,
    'fire hydrant': 0.8,
    'cell phone': 0.16,
}

CONFIDENCE_THRESHOLD = 0.5

# Focal length (in pixels) used for distance estimation: calibrate for your camera
FOCAL_LENGTH = 220

# Seconds before the same kind of object is announced again
ANNOUNCE_COOLDOWN = 3.0

# Consecutive failed frame reads tolerated before giving up
MAX_FAILED_READS = 30


def get_stream_source():
    source = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MARG_STREAM_URL", DEFAULT_STREAM_URL)
    # A bare number means a local camera index (e.g. 0 for the laptop webcam)
    return int(source) if source.isdigit() else source


class Announcer:
    """Speaks messages on a single background thread.

    pyttsx3 is not thread-safe, so all speech goes through one worker. Only one
    pending message is kept: guidance is about what is in front of the user
    *now*, so stale messages are dropped instead of piling up.
    """

    def __init__(self, rate=150, volume=0.9):
        self.rate = rate
        self.volume = volume
        self.messages = queue.Queue(maxsize=1)
        self.last_spoken = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def announce(self, key, message):
        now = time.monotonic()
        if now - self.last_spoken.get(key, float('-inf')) < ANNOUNCE_COOLDOWN:
            return
        try:
            self.messages.put_nowait(message)
        except queue.Full:
            return  # still speaking/pending; skip rather than lag behind
        self.last_spoken[key] = now

    def _worker(self):
        if sys.platform == "win32":
            try:
                import comtypes  # SAPI5 needs COM initialised on this thread
                comtypes.CoInitialize()
            except Exception:
                pass
        while True:
            message = self.messages.get()
            try:
                # A fresh engine per message avoids pyttsx3's known hang where
                # runAndWait() goes silent after the first call.
                engine = pyttsx3.init()
                engine.setProperty('rate', self.rate)
                engine.setProperty('volume', self.volume)
                engine.say(message)
                engine.runAndWait()
                engine.stop()
            except Exception as exc:
                print(f"Speech error: {exc}")


def main():
    # Initialize the YOLOv8 model (downloads yolov8n.pt on first run)
    model = YOLO('yolov8n.pt')
    announcer = Announcer()

    source = get_stream_source()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video stream: {source}")
        sys.exit(1)

    failed_reads = 0
    try:
        # Real-time object detection loop
        while True:
            ret, frame = cap.read()
            if not ret:
                failed_reads += 1
                if failed_reads >= MAX_FAILED_READS:
                    print("Failed to capture frames from the stream; stopping")
                    break
                time.sleep(0.1)
                continue
            failed_reads = 0

            # Run YOLOv8 detection on the frame
            results = model(frame, verbose=False)
            frame_height, frame_width = frame.shape[:2]

            # Path zone: only objects within this central region are considered
            path_left = frame_width / 3
            path_right = 2 * frame_width / 3

            nearest = None  # (distance, object_name, center_x)
            for result in results:
                for obj in result.boxes:
                    object_name = model.names[int(obj.cls)]
                    confidence = float(obj.conf)
                    if object_name not in objects_to_announce or confidence <= CONFIDENCE_THRESHOLD:
                        continue

                    # Bounding box coordinates (x1, y1, x2, y2)
                    x1, y1, x2, y2 = (float(v) for v in obj.xyxy[0])
                    center_x = (x1 + x2) / 2
                    box_height = max(y2 - y1, 1.0)  # Avoid division by zero

                    # Estimate distance from the known real-world height
                    distance = round(FOCAL_LENGTH * objects_to_announce[object_name] / box_height, 2)
                    print(f"Object: {object_name}, Box Height (pixels): {box_height:.0f}, "
                          f"Estimated Distance: {distance} meters")

                    if path_left <= center_x <= path_right and (nearest is None or distance < nearest[0]):
                        nearest = (distance, object_name, center_x)

            # Announce only the nearest obstacle in the walking path
            if nearest is not None:
                distance, object_name, center_x = nearest
                if center_x < frame_width / 2:
                    direction = "Move slightly to your right"
                else:
                    direction = "Move slightly to your left"
                announcer.announce(object_name, f"{object_name} detected at {distance} meters. {direction}.")

            # Visualize results
            cv2.imshow('Navigation Assist', results[0].plot())
            if cv2.waitKey(1) & 0xFF in (ord('q'), ord('f')):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
