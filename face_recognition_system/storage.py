from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .paths import FACES_DIR, PEOPLE_FILE


@dataclass(frozen=True)
class Person:
    person_id: int
    name: str


class PersonStore:
    def __init__(self, people_file: Path = PEOPLE_FILE, faces_dir: Path = FACES_DIR) -> None:
        self.people_file = people_file
        self.faces_dir = faces_dir
        self.people_file.parent.mkdir(parents=True, exist_ok=True)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.people_file.exists():
            return {"next_id": 1, "people": {}}
        with self.people_file.open("r", encoding="utf-8") as file:
            data = json.load(file)
        data.setdefault("next_id", 1)
        data.setdefault("people", {})
        return data

    def _save(self) -> None:
        with self.people_file.open("w", encoding="utf-8") as file:
            json.dump(self._data, file, ensure_ascii=False, indent=2)

    def all_people(self) -> list[Person]:
        people = [
            Person(person_id=int(person_id), name=str(name))
            for person_id, name in self._data["people"].items()
        ]
        return sorted(people, key=lambda person: person.person_id)

    def get_name(self, person_id: int) -> str:
        return str(self._data["people"].get(str(person_id), "未知"))

    def get_or_create(self, name: str) -> Person:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("姓名不能为空")

        for person in self.all_people():
            if person.name == cleaned_name:
                return person

        person_id = int(self._data["next_id"])
        self._data["next_id"] = person_id + 1
        self._data["people"][str(person_id)] = cleaned_name
        self._save()
        self.person_dir(person_id).mkdir(parents=True, exist_ok=True)
        return Person(person_id=person_id, name=cleaned_name)

    def person_dir(self, person_id: int) -> Path:
        name = self.get_name(person_id)
        safe_name = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", name).strip("_") or "person"
        return self.faces_dir / f"{person_id:03d}_{safe_name}"

    def save_face(self, person_id: int, face: np.ndarray) -> Path:
        target_dir = self.person_dir(person_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        index = len(list(target_dir.glob("*.png"))) + 1
        path = target_dir / f"{index:04d}.png"
        ok, encoded = cv2.imencode(".png", face)
        if not ok:
            raise RuntimeError("人脸图片编码失败")
        encoded.tofile(str(path))
        return path
