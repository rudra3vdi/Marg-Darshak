# Marg-Darshak

A navigation aid for visually impaired people. A Raspberry Pi camera streams live video to a laptop. The laptop runs YOLOv8 object detection and speaks guidance such as *"person detected at 2.1 meters. Move slightly to your right."*

## How it works

1. **`ProjectCode(RaspberryPi).py`** runs on the Pi. It captures frames with `picamera2` and serves them as an MJPEG stream at `http://<pi-ip>:5000/video_feed`.
2. **`ProjectCode(Laptop).py`** runs on the laptop. It reads that stream and detects objects with YOLOv8. For each object it estimates distance from the bounding-box height. It announces the nearest obstacle in the central third of the frame (the walking path) using text-to-speech.

## Setup

### Raspberry Pi

```bash
sudo apt install -y python3-picamera2 python3-opencv python3-flask
python3 "ProjectCode(RaspberryPi).py"
```

To check the stream, open `http://<pi-ip>:5000/` in a browser.

### Laptop

```bash
pip install -r requirements.txt
python "ProjectCode(Laptop).py" http://<pi-ip>:5000/video_feed
```

- With no argument, the script uses `DEFAULT_STREAM_URL` from the code. You can also set the `MARG_STREAM_URL` environment variable.
- Pass `0` to use the laptop's own webcam, which is handy for testing without the Pi.
- Press `q` (or `f`) in the video window to quit.
- The `yolov8n.pt` weights are downloaded automatically on first run.

## Tuning

- `FOCAL_LENGTH`: calibrate it for your camera. Put an object of known height at a known distance and use `FOCAL_LENGTH = box_height_px * distance_m / real_height_m`.
- `objects_to_announce`: the classes that are announced, with their approximate real heights in meters.
- `ANNOUNCE_COOLDOWN`: the number of seconds before the same kind of object is announced again.

## Limitations

The stock YOLOv8 model is trained on COCO, which has no stairs, potholes or speed bumps. To detect those, train a custom model and add the classes to `objects_to_announce`.

## Project files

- `Project Report - 1.pdf`: project report
- `Project PPT.pptx`: presentation
- `Video File.mp4`: demo video
