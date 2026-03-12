
import os
import cv2
import numpy as np

try:
	import face_recognition
	HAS_FACE_RECOGNITION = True
except ModuleNotFoundError:
	face_recognition = None
	HAS_FACE_RECOGNITION = False


ENCODING_DIR = "encodings"
FACE_SIZE = (100, 100)
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
PINK = (203, 192, 255)

if CASCADE.empty():
	raise RuntimeError("Could not load Haar cascade for face detection")


def capture_webcam_frame(window_title: str = "Face Login"):
	"""Open webcam, show preview, and capture one frame when user presses SPACE."""
	video = cv2.VideoCapture(0)
	if not video.isOpened():
		raise RuntimeError("Could not open webcam")

	frame_to_use = None
	while True:
		ret, frame = video.read()
		if not ret:
			break

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
		for (x, y, w, h) in faces:
			cv2.rectangle(frame, (x, y), (x + w, y + h), PINK, 2)

		cv2.putText(
			frame,
			"Press SPACE to capture | Q to cancel",
			(10, 30),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			(0, 255, 255),
			2,
		)
		cv2.imshow(window_title, frame)

		key = cv2.waitKey(1) & 0xFF
		if key == ord(" "):
			frame_to_use = frame.copy()
			break
		if key == ord("q"):
			break

	video.release()
	cv2.destroyAllWindows()
	return frame_to_use


def extract_face_encoding(bgr_frame):
	"""Return a face feature vector from the frame using available backend."""
	if HAS_FACE_RECOGNITION:
		rgb_frame = bgr_frame[:, :, ::-1]
		encodings = face_recognition.face_encodings(rgb_frame)
		if not encodings:
			return None
		return encodings[0]

	gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
	faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
	if len(faces) == 0:
		return None

	# Use the largest detected face for more stable matching.
	x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
	face_roi = gray[y : y + h, x : x + w]
	face_roi = cv2.resize(face_roi, FACE_SIZE)
	face_roi = cv2.equalizeHist(face_roi)

	embedding = face_roi.astype(np.float32).reshape(-1)
	norm = np.linalg.norm(embedding)
	if norm == 0:
		return None
	return embedding / norm


def compare_encodings(known_encoding, unknown_encoding, tolerance: float = 0.5) -> bool:
	"""Compare two encodings with backend-specific logic."""
	if HAS_FACE_RECOGNITION:
		result = face_recognition.compare_faces(
			[known_encoding], unknown_encoding, tolerance=tolerance
		)
		return bool(result[0])

	# OpenCV fallback: cosine similarity on normalized grayscale face embeddings.
	similarity = float(np.dot(known_encoding, unknown_encoding))
	return similarity >= 0.82


def get_encoding_path(username: str) -> str:
    os.makedirs(ENCODING_DIR, exist_ok=True)
    return os.path.join(ENCODING_DIR, f"{username}.npy")


def register_user(username: str):
	frame = capture_webcam_frame("Register Face")
	if frame is None:
		print("Registration cancelled.")
		return

	encoding = extract_face_encoding(frame)
	if encoding is None:
		print("No face detected. Try again.")
		return

	np.save(get_encoding_path(username), encoding)
	backend = "face_recognition" if HAS_FACE_RECOGNITION else "opencv-fallback"
	print(f"Face encoding saved for user: {username} ({backend})")


def authenticate_user(username: str, tolerance: float = 0.5):
    path = get_encoding_path(username)
    if not os.path.exists(path):
        print(f"No stored encoding for user: {username}")
        return

    known_encoding = np.load(path)
    frame = capture_webcam_frame("Login Face")
    if frame is None:
        print("Login cancelled.")
        return

    unknown_encoding = extract_face_encoding(frame)
    if unknown_encoding is None:
        print("No face detected. Access denied.")
        return

    if compare_encodings(known_encoding, unknown_encoding, tolerance=tolerance):
        print("User authenticated")
    else:
        print("Access denied")


def main():
	backend = "face_recognition" if HAS_FACE_RECOGNITION else "opencv-fallback"
	print(f"Authentication backend: {backend}")

	mode = input("Choose mode (register/login): ").strip().lower()
	username = input("Username: ").strip()

	if not username:
		print("Username cannot be empty.")
		return

	if mode == "register":
		register_user(username)
	elif mode == "login":
		authenticate_user(username)
	else:
		print("Invalid mode. Use register or login.")


if __name__ == "__main__":
    main()