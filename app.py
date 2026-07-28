import argparse
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp


KNOWN_FACES_DIR = Path("known_faces")
FACE_CASCADE = cv2.CascadeClassifier(
    str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
)
MP_FACE_KEY_POINTS = (1, 33, 61, 199, 263, 291)
DEEPFACE = None


@dataclass
class FaceResult:
    name: str
    expression: str
    confidence: float
    scores: dict[str, float]
    x: int
    y: int
    w: int
    h: int


@dataclass
class DetectedFace:
    x: int
    y: int
    w: int
    h: int
    landmarks: list[tuple[int, int]]


def normalize_results(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return [result]
    return []


def get_deepface():
    global DEEPFACE
    if DEEPFACE is None:
        from deepface import DeepFace

        DEEPFACE = DeepFace
    return DEEPFACE


def has_known_face_photos(db_path: Path) -> bool:
    if not db_path.exists():
        return False

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return any(
        path.is_file() and path.suffix.lower() in image_extensions
        for path in db_path.rglob("*")
    )


def detect_faces_opencv(frame) -> list[DetectedFace]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(70, 70),
    )
    detected = []
    for x, y, w, h in faces:
        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)
        landmarks = [
            (x + w // 2, y + h // 2),
            (x + w // 3, y + h // 3),
            (x + (2 * w) // 3, y + h // 3),
            (x + w // 2, y + (2 * h) // 3),
            (x + w // 3, y + (3 * h) // 4),
            (x + (2 * w) // 3, y + (3 * h) // 4),
        ]
        detected.append(DetectedFace(x, y, w, h, landmarks))
    return detected


def detect_faces_mediapipe(frame, face_detection, face_mesh) -> list[DetectedFace]:
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    detection_results = face_detection.process(rgb)
    mesh_results = face_mesh.process(rgb)
    faces: list[DetectedFace] = []

    if detection_results.detections:
        for detection in detection_results.detections:
            box = detection.location_data.relative_bounding_box
            x = max(0, int(box.xmin * width))
            y = max(0, int(box.ymin * height))
            w = min(width - x, int(box.width * width))
            h = min(height - y, int(box.height * height))
            if w < 45 or h < 45:
                continue

            landmarks = []
            for point in detection.location_data.relative_keypoints:
                px = min(width - 1, max(0, int(point.x * width)))
                py = min(height - 1, max(0, int(point.y * height)))
                landmarks.append((px, py))
            faces.append(DetectedFace(x, y, w, h, landmarks))

    if mesh_results.multi_face_landmarks:
        mesh_faces: list[DetectedFace] = []
        for face_landmarks in mesh_results.multi_face_landmarks:
            xs = [landmark.x for landmark in face_landmarks.landmark]
            ys = [landmark.y for landmark in face_landmarks.landmark]
            x = max(0, int(min(xs) * width))
            y = max(0, int(min(ys) * height))
            w = min(width - x, int((max(xs) - min(xs)) * width))
            h = min(height - y, int((max(ys) - min(ys)) * height))
            if w < 45 or h < 45:
                continue

            landmarks = []
            for index in MP_FACE_KEY_POINTS:
                landmark = face_landmarks.landmark[index]
                px = min(width - 1, max(0, int(landmark.x * width)))
                py = min(height - 1, max(0, int(landmark.y * height)))
                landmarks.append((px, py))
            mesh_faces.append(DetectedFace(x, y, w, h, landmarks))

        if mesh_faces:
            return mesh_faces

    return faces or detect_faces_opencv(frame)


def emotion_candidates(emotions: dict[str, float]) -> dict[str, float]:
    scores = {key.lower(): float(value) for key, value in emotions.items()}

    happy = scores.get("happy", 0.0)
    neutral = scores.get("neutral", 0.0)
    sad = scores.get("sad", 0.0)
    angry = scores.get("angry", 0.0)
    fear = scores.get("fear", 0.0)
    surprise = scores.get("surprise", 0.0)
    disgust = scores.get("disgust", 0.0)

    stress = min(100.0, angry * 0.45 + fear * 0.35 + sad * 0.25 + disgust * 0.25)
    anxiety = min(100.0, fear * 0.70 + surprise * 0.18 + sad * 0.18)
    chill = min(100.0, neutral * 0.65 + happy * 0.45 - angry * 0.20 - fear * 0.20)
    calm = min(100.0, neutral * 0.70 + happy * 0.20 - angry * 0.18 - fear * 0.18)
    serious = min(100.0, neutral * 0.55 + sad * 0.22 + angry * 0.18)
    focused = min(100.0, neutral * 0.48 + angry * 0.18 + sad * 0.10)
    worried = min(100.0, fear * 0.55 + sad * 0.30 + surprise * 0.12)
    tense = min(100.0, fear * 0.38 + angry * 0.34 + neutral * 0.14)
    bored = min(100.0, neutral * 0.42 + sad * 0.24 - happy * 0.15)
    confused = min(100.0, surprise * 0.35 + fear * 0.25 + neutral * 0.16)

    skeptical = min(100.0, disgust * 0.45 + angry * 0.28 + neutral * 0.14)
    irritated = min(100.0, angry * 0.65 + disgust * 0.24)
    disappointed = min(100.0, sad * 0.58 + disgust * 0.18 + neutral * 0.14)
    excited = min(100.0, happy * 0.58 + surprise * 0.34)
    playful = min(100.0, happy * 0.52 + surprise * 0.18 + neutral * 0.10)
    uncomfortable = min(100.0, fear * 0.28 + disgust * 0.26 + sad * 0.20)
    sleepy = min(100.0, neutral * 0.36 + sad * 0.22 - surprise * 0.16 - happy * 0.12)

    return {
        "happy": happy,
        "neutral": neutral,
        "sad": sad,
        "angry": angry,
        "surprised": surprise,
        "disgusted": disgust,
        "fearful": fear,
        "stressed": stress,
        "anxious-looking": anxiety,
        "worried": worried,
        "tense": tense,
        "chill": max(0.0, chill),
        "calm": max(0.0, calm),
        "serious": serious,
        "focused": focused,
        "bored": max(0.0, bored),
        "confused": confused,
        "skeptical": skeptical,
        "irritated": irritated,
        "disappointed": disappointed,
        "excited": excited,
        "playful": playful,
        "uncomfortable": uncomfortable,
        "sleepy": max(0.0, sleepy),
    }


def emotion_to_mimic(emotions: dict[str, float], dominant: str) -> tuple[str, float, dict[str, float]]:
    candidates = emotion_candidates(emotions)

    label, confidence = max(candidates.items(), key=lambda item: item[1])
    if confidence < 35:
        label = dominant or "uncertain"
    return label, confidence, candidates


def guess_identity(face_crop, db_path: Path, model_name: str) -> str:
    if not has_known_face_photos(db_path):
        return "Unknown"

    try:
        matches = get_deepface().find(
            img_path=face_crop,
            db_path=str(db_path),
            model_name=model_name,
            detector_backend="skip",
            enforce_detection=False,
            silent=True,
        )
    except Exception:
        return "Unknown"

    if not matches or matches[0].empty:
        return "Unknown"

    identity_path = Path(str(matches[0].iloc[0]["identity"]))
    return identity_path.parent.name or identity_path.stem


def analyze_faces(
    frame,
    faces: list[DetectedFace],
    db_path: Path,
    recognition_model: str,
) -> list[FaceResult]:
    results: list[FaceResult] = []
    for face in faces:
        x, y, w, h = face.x, face.y, face.w, face.h
        pad_x = int(w * 0.12)
        pad_y = int(h * 0.16)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame.shape[1], x + w + pad_x)
        y2 = min(frame.shape[0], y + h + pad_y)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        try:
            analysis = get_deepface().analyze(
                img_path=face_crop,
                actions=["emotion"],
                detector_backend="skip",
                enforce_detection=False,
                silent=True,
            )
        except Exception as error:
            print(f"Emotion analysis failed: {error}")
            results.append(FaceResult("Unknown", "analyzing", 0.0, {}, x, y, w, h))
            continue

        items = normalize_results(analysis)
        if not items:
            results.append(FaceResult("Unknown", "analyzing", 0.0, {}, x, y, w, h))
            continue

        item = items[0]
        emotions = item.get("emotion", {})
        dominant = str(item.get("dominant_emotion", "uncertain")).lower()
        expression, confidence, scores = emotion_to_mimic(emotions, dominant)
        name = guess_identity(face_crop, db_path, recognition_model)

        results.append(
            FaceResult(
                name=name,
                expression=expression,
                confidence=confidence,
                scores=scores,
                x=x,
                y=y,
                w=w,
                h=h,
            )
        )

    return results


def smooth_results(
    previous: list[FaceResult],
    current: list[FaceResult],
    alpha: float = 0.62,
) -> list[FaceResult]:
    if not previous:
        return current

    smoothed = []
    for item in current:
        match = min(
            previous,
            key=lambda old: abs((old.x + old.w / 2) - (item.x + item.w / 2))
            + abs((old.y + old.h / 2) - (item.y + item.h / 2)),
            default=None,
        )
        if not match or not item.scores:
            smoothed.append(item)
            continue

        labels = set(match.scores) | set(item.scores)
        scores = {
            label: alpha * item.scores.get(label, 0.0)
            + (1.0 - alpha) * match.scores.get(label, 0.0)
            for label in labels
        }
        expression, confidence = max(scores.items(), key=lambda score: score[1])
        smoothed.append(
            FaceResult(
                name=item.name,
                expression=expression,
                confidence=confidence,
                scores=scores,
                x=item.x,
                y=item.y,
                w=item.w,
                h=item.h,
            )
        )
    return smoothed


def draw_face_markers(frame, face: DetectedFace, color: tuple[int, int, int]) -> None:
    x, y, w, h = face.x, face.y, face.w, face.h
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    for point in face.landmarks:
        cv2.circle(frame, point, 3, color, -1)


def draw_results(
    frame,
    faces: list[DetectedFace],
    results: list[FaceResult],
    inference_age: float,
    status: str,
) -> None:
    if not faces:
        cv2.putText(
            frame,
            "No face detected - face the camera with good light",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 220, 255),
            2,
            cv2.LINE_AA,
        )

    for face in faces:
        draw_face_markers(frame, face, (40, 220, 255))

    for result in results:
        face = DetectedFace(result.x, result.y, result.w, result.h, [])
        draw_face_markers(frame, face, (0, 220, 130))

        if result.confidence > 0:
            label = f"{result.name}: {result.expression} ({result.confidence:.0f}%)"
        else:
            label = f"{result.name}: {result.expression}"
        label_y = max(26, result.y - 10)
        cv2.putText(
            frame,
            label,
            (result.x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 130),
            2,
            cv2.LINE_AA,
        )

    footer = "Status: %s | Inference only, not medical diagnosis | q quit | age %.1fs" % (
        status,
        inference_age,
    )
    cv2.putText(
        frame,
        footer,
        (12, frame.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def run_webcam(camera_index: int, refresh_seconds: float, db_path: Path, recognition_model: str) -> None:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    window_name = "Face Mimic Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)
    cv2.moveWindow(window_name, 40, 40)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    latest_results: list[FaceResult] = []
    last_analysis = 0.0
    pending: Future[list[FaceResult]] | None = None
    status = "starting"

    mp_face_detection = mp.solutions.face_detection
    mp_face_mesh = mp.solutions.face_mesh

    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.55) as face_detection,
        mp_face_mesh.FaceMesh(
            max_num_faces=3,
            refine_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        ) as face_mesh,
    ):
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            faces = detect_faces_mediapipe(frame, face_detection, face_mesh)
            now = time.time()

            if pending and pending.done():
                try:
                    latest_results = smooth_results(latest_results, pending.result())
                    status = "ready" if latest_results else "face found, no emotion yet"
                except Exception as error:
                    print(f"Background analysis failed: {error}")
                    status = "analysis error"
                pending = None
                last_analysis = now

            if faces and pending is None and now - last_analysis >= refresh_seconds:
                status = "analyzing"
                pending = executor.submit(
                    analyze_faces,
                    frame.copy(),
                    faces.copy(),
                    db_path,
                    recognition_model,
                )
            elif not faces:
                latest_results = []
                status = "no face"

            draw_results(frame, faces, latest_results, now - last_analysis, status)
            cv2.imshow(window_name, frame)
            if now - last_analysis > 2:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    capture.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize known faces and estimate visible facial expression from a webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index. Default: 0.")
    parser.add_argument(
        "--refresh",
        type=float,
        default=1.0,
        help="Seconds between AI analyses. Higher values run faster on older computers.",
    )
    parser.add_argument(
        "--known-faces",
        type=Path,
        default=KNOWN_FACES_DIR,
        help="Folder with one subfolder per person.",
    )
    parser.add_argument(
        "--recognition-model",
        default="Facenet512",
        help="DeepFace recognition model. Default: Facenet512.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_webcam(args.camera, args.refresh, args.known_faces, args.recognition_model)
