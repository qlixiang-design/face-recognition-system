from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from face_recognition_system.paths import FACE_SIZE
from face_recognition_system.recognizer import FaceRecognizer
from face_recognition_system.storage import PersonStore
from face_recognition_system.trainer import FaceTrainer


def main() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        store = PersonStore(root / "people.json", root / "faces")
        person = store.get_or_create("测试用户")

        base = np.zeros(FACE_SIZE, dtype=np.uint8)
        cv2.circle(base, (100, 92), 42, 180, -1)
        cv2.circle(base, (84, 85), 5, 40, -1)
        cv2.circle(base, (116, 85), 5, 40, -1)
        cv2.ellipse(base, (100, 112), (22, 10), 0, 0, 180, 60, 2)

        for index in range(6):
            sample = np.roll(base, shift=index - 3, axis=1)
            store.save_face(person.person_id, sample)

        model_file = root / "face_model.yml"
        result = FaceTrainer(store, root / "faces", model_file).train()
        recognizer = FaceRecognizer(store, model_file)
        name, confidence = recognizer.predict(base)

        assert result.sample_count == 6
        assert result.person_count == 1
        assert name == "测试用户"
        assert confidence > 0
        print("smoke test passed")


if __name__ == "__main__":
    main()
