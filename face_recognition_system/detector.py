from __future__ import annotations

import cv2
import numpy as np


class FaceDetector:
    """Detects frontal faces with OpenCV's built-in Haar cascade."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"无法加载人脸检测模型：{cascade_path}")

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )
        return sorted([tuple(map(int, face)) for face in faces], key=lambda item: item[2] * item[3], reverse=True)

    def crop_face(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        face = frame[y : y + h, x : x + w]
        gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        gray_face = cv2.equalizeHist(gray_face)
        return gray_face
