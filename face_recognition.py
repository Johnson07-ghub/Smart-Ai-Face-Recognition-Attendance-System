import pickle
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np


_DEFAULT_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_DEFAULT_EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
)


def _ensure_detector():
    if _DEFAULT_FACE_CASCADE.empty() or _DEFAULT_EYE_CASCADE.empty():
        raise RuntimeError(
            "OpenCV face and eye cascades are unavailable on this system."
        )


def _has_eye_pair(face_gray):
    face_height, face_width = face_gray.shape
    eye_region = face_gray[:int(face_height * 0.7), :]
    minimum_eye_size = max(8, int(face_width * 0.12))
    eyes = _DEFAULT_EYE_CASCADE.detectMultiScale(
        eye_region,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(minimum_eye_size, minimum_eye_size),
    )

    eye_centers = [
        (x + width / 2, y + height / 2)
        for x, y, width, height in eyes
    ]

    for index, (first_x, first_y) in enumerate(eye_centers):
        for second_x, second_y in eye_centers[index + 1:]:
            horizontal_distance = abs(first_x - second_x)
            vertical_distance = abs(first_y - second_y)

            if (
                face_width * 0.2 <= horizontal_distance <= face_width * 0.75
                and vertical_distance <= face_height * 0.2
            ):
                return True

    return False


def face_locations(rgb, number_of_times_to_upsample=1, model="hog"):
    _ensure_detector()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    minimum_face_size = max(30, min(gray.shape) // 10)
    faces, _, weights = _DEFAULT_FACE_CASCADE.detectMultiScale3(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(minimum_face_size, minimum_face_size),
        outputRejectLevels=True,
    )
    candidates = []

    for (x, y, width, height), weight in zip(faces, weights):
        aspect_ratio = width / height
        if not 0.75 <= aspect_ratio <= 1.35:
            continue

        top = max(0, y)
        right = min(rgb.shape[1], x + width)
        bottom = min(rgb.shape[0], y + height)
        left = max(0, x)

        candidates.append(
            (
                _has_eye_pair(gray[top:bottom, left:right]),
                width * height,
                float(weight),
                (top, right, bottom, left),
            )
        )

    if not candidates:
        return []

    _, _, _, best_location = max(
        candidates,
        key=lambda candidate: (
            candidate[0],
            candidate[1],
            candidate[2],
        )
    )
    return [best_location]


def face_encodings(rgb, face_locations):
    encodings: List[np.ndarray] = []
    for (top, right, bottom, left) in face_locations:
        face = rgb[top:bottom, left:right]
        if face.size == 0:
            encodings.append(np.zeros(128, dtype=np.float64))
            continue
        face = cv2.resize(face, (64, 64))
        if face.ndim == 3:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        image_vector = face.astype(np.float64).reshape(-1)
        if image_vector.size < 128:
            image_vector = np.pad(image_vector, (0, 128 - image_vector.size), constant_values=0.0)
        elif image_vector.size > 128:
            image_vector = image_vector[:128]
        encodings.append(image_vector.astype(np.float64))
    return encodings


def face_distance(encodings1, encoding2):
    array1 = np.asarray(encodings1, dtype=np.float64)
    array2 = np.asarray(encoding2, dtype=np.float64)
    if array1.ndim == 1:
        array1 = array1.reshape(1, -1)
    return np.linalg.norm(array1 - array2, axis=1)


def compare_faces(known_encodings, face_encoding_to_check, tolerance=0.45):
    if not known_encodings:
        return []
    distances = face_distance(known_encodings, face_encoding_to_check)
    return distances <= tolerance
