from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .paths import FACE_SIZE, FACES_DIR, MODEL_FILE, MODELS_DIR
from .storage import PersonStore


@dataclass(frozen=True)
class TrainingResult:
    sample_count: int
    person_count: int
    model_file: Path


def create_lbph_recognizer() -> cv2.face.LBPHFaceRecognizer:
    if not hasattr(cv2, "face"):
        raise RuntimeError("当前 OpenCV 缺少 cv2.face，请安装 opencv-contrib-python。")
    return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)


class FaceTrainer:
    def __init__(
        self,
        store: PersonStore,
        faces_dir: Path = FACES_DIR,
        model_file: Path = MODEL_FILE,
    ) -> None:
        self.store = store
        self.faces_dir = faces_dir
        self.model_file = model_file

    def train(self) -> TrainingResult:
        images: list[np.ndarray] = []
        labels: list[int] = []
        used_people: set[int] = set()

        for person in self.store.all_people():
            person_dir = self.store.person_dir(person.person_id)
            for image_path in sorted(person_dir.glob("*.png")):
                raw = np.fromfile(str(image_path), dtype=np.uint8)
                image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    continue
                resized = cv2.resize(image, FACE_SIZE)
                images.append(resized)
                labels.append(person.person_id)
                used_people.add(person.person_id)

        if not images:
            raise RuntimeError("没有可训练的人脸样本，请先录入人脸。")

        recognizer = create_lbph_recognizer()
        recognizer.train(images, np.array(labels, dtype=np.int32))
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        recognizer.write(str(self.model_file))

        return TrainingResult(
            sample_count=len(images),
            person_count=len(used_people),
            model_file=self.model_file,
        )
