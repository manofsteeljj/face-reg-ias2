import os
import sys
import math

import cv2
import numpy as np


face_cascade = cv2.CascadeClassifier(
	cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")

ENCODINGS_DIR = "encodings"
MODELS_DIR = "models"

AGE_PROTO = os.path.join(MODELS_DIR, "age_deploy.prototxt")
AGE_MODEL = os.path.join(MODELS_DIR, "age_net.caffemodel")
GENDER_PROTO = os.path.join(MODELS_DIR, "gender_deploy.prototxt")
GENDER_MODEL = os.path.join(MODELS_DIR, "gender_net.caffemodel")

AGE_BUCKETS = [
	"(0-2)",
	"(4-6)",
	"(8-12)",
	"(15-20)",
	"(25-32)",
	"(38-43)",
	"(48-53)",
	"(60-100)",
]
GENDER_BUCKETS = ["Male", "Female"]

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

_age_net = None
_gender_net = None
_age_gender_attempted_load = False


def detect_faces(gray_image):
	"""Return face boxes detected in a grayscale image."""
	return face_cascade.detectMultiScale(
		gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
	)


def encode_face_from_gray(gray_image, face_box):
	"""Create a fixed-size encoding for the provided face box."""
	x, y, w, h = face_box
	face_roi = gray_image[y : y + h, x : x + w]
	if face_roi.size == 0:
		return None
	face_resized = cv2.resize(face_roi, (100, 100))
	return face_resized.flatten().astype(np.float32)


def register_face_encoding(name, face_encoding):
	"""Save a face encoding for a user name."""
	os.makedirs(ENCODINGS_DIR, exist_ok=True)
	save_path = os.path.join(ENCODINGS_DIR, f"{name}.npy")
	np.save(save_path, face_encoding)
	return save_path


def _load_age_gender_nets():
	"""Lazily load age/gender models once; returns True when ready."""
	global _age_net, _gender_net, _age_gender_attempted_load

	if _age_net is not None and _gender_net is not None:
		return True

	if _age_gender_attempted_load:
		return False

	_age_gender_attempted_load = True

	if not (
		os.path.exists(AGE_PROTO)
		and os.path.exists(AGE_MODEL)
		and os.path.exists(GENDER_PROTO)
		and os.path.exists(GENDER_MODEL)
	):
		print(
			"Age/Gender models not found. Prediction disabled until model files are added to 'models/'."
		)
		return False

	try:
		_age_net = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
		_gender_net = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)
		return True
	except Exception as exc:
		print(f"Warning: Could not load age/gender models: {exc}")
		_age_net = None
		_gender_net = None
		return False


def predict_age_gender(frame, face_box):
	"""Predict age range and gender for a detected face region.

	Returns (gender_label, gender_conf, age_label, age_conf).
	"""
	if not _load_age_gender_nets():
		return "Unknown", 0.0, "Unknown", 0.0

	x, y, w, h = face_box
	pad = int(max(w, h) * 0.15)
	x1 = max(0, x - pad)
	y1 = max(0, y - pad)
	x2 = min(frame.shape[1], x + w + pad)
	y2 = min(frame.shape[0], y + h + pad)

	face_img = frame[y1:y2, x1:x2]
	if face_img is None or face_img.size == 0:
		return "Unknown", 0.0, "Unknown", 0.0

	blob = cv2.dnn.blobFromImage(
		face_img,
		scalefactor=1.0,
		size=(227, 227),
		mean=MODEL_MEAN_VALUES,
		swapRB=False,
	)

	_gender_net.setInput(blob)
	gender_preds = _gender_net.forward()[0]
	gender_idx = int(np.argmax(gender_preds))
	gender_label = GENDER_BUCKETS[gender_idx]
	gender_conf = float(gender_preds[gender_idx])

	_age_net.setInput(blob)
	age_preds = _age_net.forward()[0]
	age_idx = int(np.argmax(age_preds))
	age_label = AGE_BUCKETS[age_idx]
	age_conf = float(age_preds[age_idx])

	return gender_label, gender_conf, age_label, age_conf


def detect_emotion(gray_face_roi):
	"""Return exactly two emotions with percentages.

	Returns: (label, happy_pct, sad_pct)
		- label is either "Happy" or "Sad" (and nothing else)
		- happy_pct + sad_pct == 100

	Note: This is a heuristic based on smile detection, not a trained emotion model.
	"""
	if gray_face_roi is None or gray_face_roi.size == 0 or smile_cascade.empty():
		return "Sad", 50, 50

	# Smile tends to appear in the lower part of the face.
	h = gray_face_roi.shape[0]
	lower = gray_face_roi[int(h * 0.45) : h, :]
	if lower.size == 0:
		lower = gray_face_roi

	lower_area = int(lower.shape[0] * lower.shape[1])
	if lower_area <= 0:
		return "Sad", 50, 50

	# Preprocess to improve Haar detection stability.
	lower_eq = cv2.equalizeHist(lower)

	smiles = smile_cascade.detectMultiScale(
		lower_eq,
		scaleFactor=1.4,
		minNeighbors=12,
		minSize=(20, 20),
	)

	# Compute a simple smile "strength" ratio (0..1-ish).
	best_ratio = 0.0
	for (_, __, w, h2) in smiles:
		ratio = (float(w) * float(h2)) / float(lower_area)
		if ratio > best_ratio:
			best_ratio = ratio

	# Map smile ratio -> probability of Happy.
	# Keep it smooth (avoid 0/100 extremes) so you get meaningful percentages.
	# ratio ~0.00 -> low Happy, ratio ~0.05 -> high Happy.
	score = max(0.0, min(1.0, best_ratio / 0.05))
	p_happy = 0.15 + (0.80 * score)
	p_happy += 0.05 * min(1.0, len(smiles) / 3.0)
	p_happy = max(0.0, min(1.0, p_happy))

	happy_pct = int(round(p_happy * 100.0))
	sad_pct = 100 - happy_pct
	label = "Happy" if happy_pct >= sad_pct else "Sad"
	return label, happy_pct, sad_pct


def open_camera():
	backend_options = [
		("DSHOW", cv2.CAP_DSHOW),
		("MSMF", cv2.CAP_MSMF),
		("ANY", cv2.CAP_ANY),
	]

	for backend_name, backend in backend_options:
		for index in range(10):
			candidate = cv2.VideoCapture(index, backend)
			if not candidate.isOpened():
				candidate.release()
				continue

			ret, frame = candidate.read()
			if ret and frame is not None:
				print(f"Using camera index: {index} (backend: {backend_name})")
				return candidate

			candidate.release()

	return None


def register_user(camera, name):
	"""Capture the user's face and save the facial encoding to disk."""
	os.makedirs(ENCODINGS_DIR, exist_ok=True)
	print(
		f"Enrolling '{name}'. Look at the camera. Press SPACE to capture, Q to cancel."
	)

	while True:
		ret, frame = camera.read()
		if not ret or frame is None:
			print("Error: Failed to read frame from camera.")
			return False

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		faces = face_cascade.detectMultiScale(
			gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
		)

		for (x, y, w, h) in faces:
			cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
			face_roi = gray[y : y + h, x : x + w]
			emotion, happy_pct, sad_pct = detect_emotion(face_roi)
			gender, gender_conf, age, age_conf = predict_age_gender(frame, (x, y, w, h))
			emotion_pct = happy_pct if emotion == "Happy" else sad_pct
			cv2.putText(
				frame,
				f"Name: {name}",
				(x, max(20, y - 10)),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.7,
				(0, 255, 0),
				2,
			)
			cv2.putText(
				frame,
				f"{gender} {int(round(gender_conf * 100))}% | Age {age}",
				(x, y + h + 20),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.55,
				(0, 255, 0),
				2,
			)
			cv2.putText(
				frame,
				f"{emotion} {emotion_pct}%",
				(x, y + h + 40),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.55,
				(0, 255, 0),
				2,
			)

		cv2.putText(
			frame,
			"SPACE=Capture Q=Cancel",
			(10, 30),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			(255, 255, 0),
			2,
		)
		cv2.putText(
			frame,
			f"Registering: {name}",
			(10, 60),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			(0, 255, 0),
			2,
		)
		cv2.imshow("Register User", frame)

		key = cv2.waitKey(1) & 0xFF
		if key == ord("q"):
			cv2.destroyWindow("Register User")
			return False
		if key == ord(" "):
			if len(faces) == 0:
				print("No face detected. Try again.")
				continue

			# Crop face region, resize to fixed size, and flatten into a 1-D encoding.
			x, y, w, h = faces[0]
			face_roi = gray[y : y + h, x : x + w]
			face_resized = cv2.resize(face_roi, (100, 100))
			encoding = face_resized.flatten().astype(np.float32)

			save_path = os.path.join(ENCODINGS_DIR, f"{name}.npy")
			np.save(save_path, encoding)
			print(f"Face enrolled and saved to '{save_path}'.")

			cv2.destroyWindow("Register User")
			return True


def compare_faces(known_encoding, unknown_encoding, tolerance=0.6):
	"""Compare two face encodings using normalized Euclidean distance.

	Returns True when the distance is within the tolerance threshold.
	"""
	distance = np.linalg.norm(known_encoding - unknown_encoding) / float(
		len(known_encoding)
	)
	return distance <= tolerance


def face_distance(known_encoding, unknown_encoding):
	"""Return normalized Euclidean distance between two encodings."""
	return np.linalg.norm(known_encoding - unknown_encoding) / float(len(known_encoding))


def load_registered_encodings():
	"""Load all registered user encodings from ENCODINGS_DIR."""
	known_faces = []

	if not os.path.isdir(ENCODINGS_DIR):
		return known_faces

	for filename in os.listdir(ENCODINGS_DIR):
		if not filename.lower().endswith(".npy"):
			continue

		name = os.path.splitext(filename)[0]
		path = os.path.join(ENCODINGS_DIR, filename)
		try:
			encoding = np.load(path)
			known_faces.append((name, encoding))
		except Exception as exc:
			print(f"Warning: Could not load '{path}': {exc}")

	return known_faces


def recognize_face(face_encoding, known_faces, tolerance=0.6):
	"""Find the best matching registered name for a face encoding."""
	best_name = "Unknown"
	best_distance = float("inf")

	for known_name, known_encoding in known_faces:
		distance = face_distance(known_encoding, face_encoding)
		if distance < best_distance:
			best_distance = distance
			best_name = known_name

	if best_distance <= tolerance:
		return best_name, best_distance
	return "Unknown", best_distance


def authenticate_user(camera, name):
	"""Capture webcam image, extract encoding, and compare with stored encoding."""
	encoding_path = os.path.join(ENCODINGS_DIR, f"{name}.npy")
	if not os.path.exists(encoding_path):
		print(f"No enrolled face found for '{name}'. Please register first.")
		return False

	known_encoding = np.load(encoding_path)
	print(
		f"Authenticating '{name}'. Look at the camera. Press SPACE to scan, Q to cancel."
	)

	while True:
		ret, frame = camera.read()
		if not ret or frame is None:
			print("Error: Failed to read frame from camera.")
			return False

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		faces = face_cascade.detectMultiScale(
			gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
		)

		for (x, y, w, h) in faces:
			cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
			face_roi = gray[y : y + h, x : x + w]
			emotion, happy_pct, sad_pct = detect_emotion(face_roi)
			gender, gender_conf, age, age_conf = predict_age_gender(frame, (x, y, w, h))
			emotion_pct = happy_pct if emotion == "Happy" else sad_pct
			cv2.putText(
				frame,
				f"Registered: {name}",
				(x, max(20, y - 10)),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.65,
				(0, 200, 255),
				2,
			)
			cv2.putText(
				frame,
				f"{gender} {int(round(gender_conf * 100))}% | Age {age}",
				(x, y + h + 20),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.5,
				(0, 200, 255),
				2,
			)
			cv2.putText(
				frame,
				f"{emotion} {emotion_pct}%",
				(x, y + h + 38),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.5,
				(0, 200, 255),
				2,
			)

		cv2.putText(
			frame,
			"SPACE=Scan Q=Cancel",
			(10, 30),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			(255, 255, 0),
			2,
		)
		cv2.putText(
			frame,
			f"Scanning for: {name}",
			(10, 60),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			(0, 200, 255),
			2,
		)

		cv2.imshow("Face Login", frame)
		key = cv2.waitKey(1) & 0xFF

		if key == ord("q"):
			cv2.destroyWindow("Face Login")
			return False
		if key == ord(" "):
			if len(faces) == 0:
				print("No face detected. Try again.")
				continue

			x, y, w, h = faces[0]
			face_roi = gray[y : y + h, x : x + w]
			face_resized = cv2.resize(face_roi, (100, 100))
			unknown_encoding = face_resized.flatten().astype(np.float32)

			result = compare_faces(known_encoding, unknown_encoding)
			cv2.destroyWindow("Face Login")

			if result:
				print(f"Access granted. Welcome, {name}!")
				return True
			print("Access denied. Face did not match.")
			return False


def register_user_from_frame(name, frame):
	"""Register a user from a single BGR frame.

	Returns (success, message).
	"""
	if not name:
		return False, "Name is required."

	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	faces = detect_faces(gray)
	if len(faces) == 0:
		return False, "No face detected in frame."

	encoding = encode_face_from_gray(gray, faces[0])
	if encoding is None:
		return False, "Face could not be encoded."

	save_path = register_face_encoding(name, encoding)
	return True, f"User '{name}' registered at '{save_path}'."


def authenticate_user_from_frame(name, frame, tolerance=0.6):
	"""Authenticate a user from a single BGR frame.

	Returns (success, message).
	"""
	if not name:
		return False, "Name is required."

	encoding_path = os.path.join(ENCODINGS_DIR, f"{name}.npy")
	if not os.path.exists(encoding_path):
		return False, f"No enrolled face found for '{name}'."

	known_encoding = np.load(encoding_path)
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	faces = detect_faces(gray)
	if len(faces) == 0:
		return False, "No face detected in frame."

	unknown_encoding = encode_face_from_gray(gray, faces[0])
	if unknown_encoding is None:
		return False, "Face could not be encoded."

	result = compare_faces(known_encoding, unknown_encoding, tolerance=tolerance)
	if result:
		return True, f"Access granted. Welcome, {name}!"
	return False, "Access denied. Face did not match."


def analyze_frame(frame, known_faces=None, tolerance=0.6):
	"""Annotate a frame with recognition and emotion labels.

	Returns (annotated_frame, detections).
	"""
	if known_faces is None:
		known_faces = load_registered_encodings()

	annotated = frame.copy()
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	faces = detect_faces(gray)
	detections = []

	for (x, y, w, h) in faces:
		face_roi = gray[y : y + h, x : x + w]
		emotion, happy_pct, sad_pct = detect_emotion(face_roi)
		gender, gender_conf, age, age_conf = predict_age_gender(frame, (x, y, w, h))
		emotion_pct = happy_pct if emotion == "Happy" else sad_pct
		face_encoding = encode_face_from_gray(gray, (x, y, w, h))
		if face_encoding is None:
			continue

		name, distance = recognize_face(face_encoding, known_faces, tolerance=tolerance)
		if name == "Unknown":
			box_color = (0, 0, 255)
			label = "Unknown"
		else:
			box_color = (0, 255, 0)
			label = name

		cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)
		cv2.putText(
			annotated,
			label,
			(x, max(20, y - 10)),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			box_color,
			2,
		)
		cv2.putText(
			annotated,
			f"{gender} {int(round(gender_conf * 100))}% | Age {age}",
			(x, y + h + 20),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.55,
			box_color,
			2,
		)
		cv2.putText(
			annotated,
			f"{emotion} {emotion_pct}%",
			(x, y + h + 40),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.55,
			box_color,
			2,
		)

		detections.append(
			{
				"name": label,
				"gender": gender,
				"gender_conf": round(gender_conf * 100.0, 2),
				"age": age,
				"age_conf": round(age_conf * 100.0, 2),
				"emotion": emotion,
				"emotion_pct": emotion_pct,
				"distance": float(distance),
			}
		)

	cv2.putText(
		annotated,
		f"Registered faces: {len(known_faces)}",
		(10, 30),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.7,
		(255, 255, 0),
		2,
	)

	return annotated, detections


def run_detection(camera):
	"""Live face recognition loop using registered encodings."""
	known_faces = load_registered_encodings()
	if known_faces:
		print(f"Loaded {len(known_faces)} registered face(s).")
	else:
		print("No registered faces found. Showing detection only.")

	print("Running face detection. Press Q to quit.")

	while True:
		ret, frame = camera.read()
		if not ret or frame is None:
			print("Error: Failed to read frame from camera.")
			break

		frame, _ = analyze_frame(frame, known_faces=known_faces)
		cv2.imshow("Face Detection", frame)

		if cv2.waitKey(1) & 0xFF == ord("q"):
			break


def main():
	camera = open_camera()
	if camera is None:
		print(
			"Error: Could not open any camera (tried indexes 0-9 on DSHOW/MSMF/ANY)."
		)
		raise SystemExit(1)

	try:
		if "--register" in sys.argv:
			name = input("Enter user name to register: ").strip()
			if name:
				register_user(camera, name)
			else:
				print("No name provided. Exiting.")
		elif "--login" in sys.argv:
			name = input("Enter user name to authenticate: ").strip()
			if name:
				authenticate_user(camera, name)
			else:
				print("No name provided. Exiting.")
		else:
			run_detection(camera)
	finally:
		camera.release()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()