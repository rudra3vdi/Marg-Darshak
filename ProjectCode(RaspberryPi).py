# Code for sending the live feed from raspberry pi to laptop for computation
#
# Run on the Raspberry Pi, then open http://<pi-ip>:5000/video_feed from the laptop.
import atexit

import cv2
from flask import Flask, Response
from picamera2 import Picamera2

app = Flask(__name__)

camera = Picamera2()
camera.configure(camera.create_preview_configuration(main={"format": 'XRGB8888', "size": (640, 480)}))
camera.start()
atexit.register(camera.stop)


def generate_frames():
    while True:
        # XRGB8888 arrives as a 4-channel BGRA array; JPEG needs 3-channel BGR
        frame = cv2.cvtColor(camera.capture_array(), cv2.COLOR_BGRA2BGR)
        ok, buffer = cv2.imencode('.jpg', frame)
        if not ok:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/')
def index():
    return '<h1>Marg-Darshak camera</h1><img src="/video_feed">'


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
