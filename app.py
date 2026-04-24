import threading

import cv2
from flask import Flask, Response, jsonify, render_template, request

from face_recog import (
	analyze_frame,
	authenticate_user_from_frame,
	load_registered_encodings,
	open_camera,
	register_user_from_frame,
)


app = Flask(__name__)

camera_lock = threading.Lock()
_camera = None


def get_camera():
	global _camera
	with camera_lock:
		if _camera is None or not _camera.isOpened():
			_camera = open_camera()
		if _camera is None:
			raise RuntimeError("Could not open camera.")
		return _camera


def read_frame():
	camera = get_camera()
	with camera_lock:
		ret, frame = camera.read()
	if not ret or frame is None:
		raise RuntimeError("Failed to read frame from camera.")
	return frame


def generate_frames():
	while True:
		try:
			known_faces = load_registered_encodings()
			frame = read_frame()
			annotated, _ = analyze_frame(frame, known_faces=known_faces)
			ok, buffer = cv2.imencode(".jpg", annotated)
			if not ok:
				continue

			yield (
				b"--frame\r\n"
				b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
			)
		except Exception:
			break


@app.route("/")
def index():
	users = [name for name, _ in load_registered_encodings()]
	return render_template("index.html", users=users)


@app.route("/video_feed")
def video_feed():
	return Response(
		generate_frames(),
		mimetype="multipart/x-mixed-replace; boundary=frame",
	)


@app.route("/api/register", methods=["POST"])
def api_register():
	name = request.form.get("name", "").strip()
	if not name:
		return jsonify({"ok": False, "message": "Name is required."}), 400

	try:
		frame = read_frame()
		ok, message = register_user_from_frame(name, frame)
		status_code = 200 if ok else 400
		return jsonify({"ok": ok, "message": message}), status_code
	except Exception as exc:
		return jsonify({"ok": False, "message": str(exc)}), 500


@app.route("/api/login", methods=["POST"])
def api_login():
	name = request.form.get("name", "").strip()
	if not name:
		return jsonify({"ok": False, "message": "Name is required."}), 400

	try:
		frame = read_frame()
		ok, message = authenticate_user_from_frame(name, frame)
		status_code = 200 if ok else 401
		return jsonify({"ok": ok, "message": message}), status_code
	except Exception as exc:
		return jsonify({"ok": False, "message": str(exc)}), 500


@app.route("/api/users")
def api_users():
	users = [name for name, _ in load_registered_encodings()]
	return jsonify({"ok": True, "users": users})


if __name__ == "__main__":
	app.run(host="127.0.0.1", port=5000, debug=True)
