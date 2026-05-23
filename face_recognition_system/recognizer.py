from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .paths import FACE_SIZE, MODEL_FILE
from .storage import PersonStore
from .trainer import create_lbph_recognizer


class FaceRecognizer:
    def __init__(self, store: PersonStore, model_file: Path = MODEL_FILE) -> None:
        self.store = store
        self.model_file = model_file
        self._recognizer = None
        self.reload()

    @property
    def ready(self) -> bool:
        return self._recognizer is not None

    def reload(self) -> None:
        if not self.model_file.exists():
            self._recognizer = None
            return
        recognizer = create_lbph_recognizer()
        recognizer.read(str(self.model_file))
        self._recognizer = recognizer

    def predict(self, face: np.ndarray) -> tuple[str, float]:
        if self._recognizer is None:
            return "未训练", 0.0

        face = cv2.resize(face, FACE_SIZE)
        label, distance = self._recognizer.predict(face)
        confidence = max(0.0, min(100.0, 100.0 - float(distance)))

        if distance > 75:
            return "未知", confidence
        return self.store.get_name(int(label)), confidence
