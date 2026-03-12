import base64
import os

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from face import compare_encodings, extract_face_encoding, get_encoding_path

app = Flask(__name__)
app.url_map.strict_slashes = False

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if CASCADE.empty():
    raise RuntimeError("Could not load Haar cascade for face detection")


def decode_data_url_to_bgr(image_data_url: str):
    """Decode a browser data URL into an OpenCV BGR frame."""
    if not image_data_url or "," not in image_data_url:
        return None

    _, encoded = image_data_url.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/register")
def register_page():
    return render_template("register.html")


@app.post("/api/register")
@app.post("/api/register/")
def register():
    payload = request.get_json(silent=True) or {}
    username = (payload.get("username") or "").strip()
    image_data = payload.get("image")

    if not username:
        return jsonify({"ok": False, "message": "Username is required."}), 400

    frame = decode_data_url_to_bgr(image_data)
    if frame is None:
        return jsonify({"ok": False, "message": "Invalid image payload."}), 400

    encoding = extract_face_encoding(frame)
    if encoding is None:
        return jsonify({"ok": False, "message": "No face detected."}), 400

    np.save(get_encoding_path(username), encoding)
    return jsonify({"ok": True, "message": f"Face registered for {username}."})


@app.post("/api/login")
@app.post("/api/login/")
def login():
    payload = request.get_json(silent=True) or {}
    username = (payload.get("username") or "").strip()
    image_data = payload.get("image")

    if not username:
        return jsonify({"ok": False, "message": "Username is required."}), 400

    encoding_path = get_encoding_path(username)
    if not os.path.exists(encoding_path):
        return jsonify({"ok": False, "message": "No registered face for this user."})

    frame = decode_data_url_to_bgr(image_data)
    if frame is None:
        return jsonify({"ok": False, "message": "Invalid image payload."}), 400

    unknown_encoding = extract_face_encoding(frame)
    if unknown_encoding is None:
        return jsonify({"ok": False, "message": "No face detected."}), 400

    known_encoding = np.load(encoding_path)
    authenticated = compare_encodings(known_encoding, unknown_encoding)

    if authenticated:
        return jsonify({"ok": True, "message": "User authenticated"})
    return jsonify({"ok": False, "message": "Access denied"})


@app.post("/api/detect")
@app.post("/api/detect/")
def detect():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")

    frame = decode_data_url_to_bgr(image_data)
    if frame is None:
        return jsonify({"ok": False, "message": "Invalid image payload.", "boxes": []}), 400

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    boxes = [
        {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        for (x, y, w, h) in faces
    ]

    return jsonify({"ok": True, "boxes": boxes})


if __name__ == "__main__":
    app.run(debug=True)
