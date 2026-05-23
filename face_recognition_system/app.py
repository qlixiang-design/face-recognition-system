from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from .detector import FaceDetector
from .paths import FACE_SIZE
from .recognizer import FaceRecognizer
from .storage import PersonStore
from .trainer import FaceTrainer


class FaceRecognitionApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("人脸识别系统")
        self.root.geometry("980x680")
        self.root.minsize(860, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.store = PersonStore()
        self.detector = FaceDetector()
        self.trainer = FaceTrainer(self.store)
        self.recognizer = FaceRecognizer(self.store)

        self.capture: cv2.VideoCapture | None = None
        self.camera_running = False
        self.recognizing = False
        self.capture_person_id: int | None = None
        self.capture_person_name = ""
        self.capture_total = 40
        self.capture_remaining = 0
        self.frame_count = 0
        self.current_frame = None
        self.preview_image = None

        self.name_var = tk.StringVar()
        self.status_var = tk.StringVar(value="请先打开摄像头")
        self.people_var = tk.StringVar(value=self._people_text())
        self.label_font = self._load_label_font()

        self._build_ui()
        self._refresh_button_states()

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=0)
        self.root.rowconfigure(0, weight=1)

        preview_frame = ttk.Frame(self.root, padding=14)
        preview_frame.grid(row=0, column=0, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        side = ttk.Frame(self.root, padding=(0, 14, 14, 14), width=260)
        side.grid(row=0, column=1, sticky="ns")
        side.grid_propagate(False)

        title = ttk.Label(side, text="人脸识别系统", font=("Microsoft YaHei UI", 18, "bold"))
        title.pack(anchor="w", pady=(0, 18))

        name_label = ttk.Label(side, text="姓名")
        name_label.pack(anchor="w")
        self.name_entry = ttk.Entry(side, textvariable=self.name_var, font=("Microsoft YaHei UI", 11))
        self.name_entry.pack(fill="x", pady=(6, 14))

        self.open_button = ttk.Button(side, text="打开摄像头", command=self.toggle_camera)
        self.open_button.pack(fill="x", pady=4)

        self.capture_button = ttk.Button(side, text="录入人脸", command=self.start_capture)
        self.capture_button.pack(fill="x", pady=4)

        self.train_button = ttk.Button(side, text="训练模型", command=self.train_model)
        self.train_button.pack(fill="x", pady=4)

        self.recognize_button = ttk.Button(side, text="开始识别", command=self.toggle_recognition)
        self.recognize_button.pack(fill="x", pady=4)

        self.stop_button = ttk.Button(side, text="关闭摄像头", command=self.stop_camera)
        self.stop_button.pack(fill="x", pady=(4, 18))

        people_title = ttk.Label(side, text="已录入人员", font=("Microsoft YaHei UI", 11, "bold"))
        people_title.pack(anchor="w")
        people_box = tk.Label(
            side,
            textvariable=self.people_var,
            anchor="nw",
            justify="left",
            bg="#f6f8fa",
            relief="solid",
            bd=1,
            padx=10,
            pady=10,
            height=8,
            font=("Microsoft YaHei UI", 10),
        )
        people_box.pack(fill="x", pady=(6, 18))

        status_title = ttk.Label(side, text="状态", font=("Microsoft YaHei UI", 11, "bold"))
        status_title.pack(anchor="w")
        status = tk.Label(
            side,
            textvariable=self.status_var,
            anchor="nw",
            justify="left",
            wraplength=230,
            bg="#eef6ff",
            relief="solid",
            bd=1,
            padx=10,
            pady=10,
            height=5,
            font=("Microsoft YaHei UI", 10),
        )
        status.pack(fill="x", pady=(6, 0))

        ttk.Button(side, text="退出", command=self.close).pack(side="bottom", fill="x")

        self._show_placeholder()

    def run(self) -> None:
        self.root.mainloop()

    def toggle_camera(self) -> None:
        if self.camera_running:
            self.stop_camera()
            return
        self.start_camera()

    def start_camera(self) -> None:
        if self.camera_running:
            return

        capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(0)

        if not capture.isOpened():
            messagebox.showerror("摄像头错误", "无法打开摄像头，请检查权限或设备占用。")
            self.status_var.set("无法打开摄像头")
            return

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture = capture
        self.camera_running = True
        self.status_var.set("摄像头已打开")
        self._refresh_button_states()
        self._update_frame()

    def stop_camera(self) -> None:
        self.camera_running = False
        self.recognizing = False
        self.capture_remaining = 0
        self.capture_person_id = None

        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.status_var.set("摄像头已关闭")
        self._show_placeholder()
        self._refresh_button_states()

    def start_capture(self) -> None:
        if not self.camera_running:
            messagebox.showinfo("提示", "请先打开摄像头。")
            return

        name = self.name_var.get().strip()
        if not name:
            messagebox.showinfo("提示", "请先输入姓名。")
            self.name_entry.focus_set()
            return

        try:
            person = self.store.get_or_create(name)
        except ValueError as exc:
            messagebox.showwarning("姓名无效", str(exc))
            return

        self.capture_person_id = person.person_id
        self.capture_person_name = person.name
        self.capture_remaining = self.capture_total
        self.people_var.set(self._people_text())
        self.status_var.set(f"正在录入 {person.name}，请正对摄像头")
        self._refresh_button_states()

    def train_model(self) -> None:
        self.status_var.set("正在训练模型...")
        self._refresh_button_states(training=True)

        def worker() -> None:
            try:
                result = self.trainer.train()
                self.recognizer.reload()
            except Exception as exc:  # noqa: BLE001 - surface the real error in the UI.
                self.root.after(0, lambda error=exc: self._training_failed(error))
                return
            self.root.after(0, lambda: self._training_done(result.sample_count, result.person_count))

        threading.Thread(target=worker, daemon=True).start()

    def toggle_recognition(self) -> None:
        if not self.camera_running:
            messagebox.showinfo("提示", "请先打开摄像头。")
            return

        if not self.recognizer.ready:
            messagebox.showinfo("提示", "请先训练模型。")
            return

        self.recognizing = not self.recognizing
        if self.recognizing:
            self.status_var.set("正在实时识别")
        else:
            self.status_var.set("已停止识别")
        self._refresh_button_states()

    def close(self) -> None:
        self.stop_camera()
        self.root.destroy()

    def _update_frame(self) -> None:
        if not self.camera_running or self.capture is None:
            return

        ok, frame = self.capture.read()
        if not ok:
            self.status_var.set("读取摄像头画面失败")
            self.root.after(30, self._update_frame)
            return

        self.frame_count += 1
        frame = cv2.flip(frame, 1)
        faces = self.detector.detect(frame)
        display = frame.copy()

        for index, box in enumerate(faces):
            face = self.detector.crop_face(frame, box)
            label = "检测到人脸"
            color = (80, 190, 120)

            if self.recognizing:
                name, confidence = self.recognizer.predict(face)
                label = f"{name} {confidence:.0f}%"
                color = (70, 170, 255) if name != "未知" else (70, 70, 255)

            self._draw_face_box(display, box, label, color)

            if index == 0:
                self._maybe_save_face_sample(face)

        if self.capture_remaining > 0 and not faces and self.frame_count % 12 == 0:
            self.status_var.set(f"正在录入 {self.capture_person_name}：请把脸放到画面中央")

        self._show_frame(display)
        self.root.after(15, self._update_frame)

    def _maybe_save_face_sample(self, face) -> None:
        if self.capture_remaining <= 0 or self.capture_person_id is None:
            return

        if self.frame_count % 3 != 0:
            return

        resized = cv2.resize(face, FACE_SIZE)
        self.store.save_face(self.capture_person_id, resized)
        saved_count = self.capture_total - self.capture_remaining + 1
        self.capture_remaining -= 1
        self.status_var.set(f"正在录入 {self.capture_person_name}：{saved_count}/{self.capture_total}")

        if self.capture_remaining == 0:
            name = self.capture_person_name
            self.capture_person_id = None
            self.capture_person_name = ""
            self.people_var.set(self._people_text())
            self.status_var.set(f"{name} 的人脸样本录入完成，请训练模型")
            self._refresh_button_states()

    def _show_frame(self, frame) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((700, 620), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self.preview_image, text="")

    def _show_placeholder(self) -> None:
        self.preview_label.configure(
            image="",
            text="摄像头预览",
            font=("Microsoft YaHei UI", 22, "bold"),
            foreground="#687385",
        )

    def _draw_face_box(self, frame, box: tuple[int, int, int, int], label: str, color: tuple[int, int, int]) -> None:
        x, y, w, h = box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label_y = max(28, y - 10)
        cv2.rectangle(frame, (x, label_y - 30), (x + max(180, w), label_y + 6), color, -1)
        self._draw_chinese_text(frame, label, (x + 8, label_y - 28))

    def _draw_chinese_text(self, frame: np.ndarray, text: str, position: tuple[int, int]) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.text(position, text, font=self.label_font, fill=(255, 255, 255))
        frame[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def _load_label_font(self) -> ImageFont.ImageFont:
        font_candidates = [
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("C:/Windows/Fonts/simsun.ttc"),
        ]
        for font_path in font_candidates:
            if font_path.exists():
                return ImageFont.truetype(str(font_path), 24)
        return ImageFont.load_default()

    def _people_text(self) -> str:
        people = self.store.all_people()
        if not people:
            return "暂无人员"
        return "\n".join(f"{person.person_id:03d}  {person.name}" for person in people)

    def _refresh_button_states(self, training: bool = False) -> None:
        camera_state = tk.NORMAL if self.camera_running else tk.DISABLED
        idle_state = tk.DISABLED if training or self.capture_remaining > 0 else tk.NORMAL

        self.open_button.configure(text="关闭摄像头" if self.camera_running else "打开摄像头")
        self.capture_button.configure(state=camera_state if idle_state == tk.NORMAL else tk.DISABLED)
        self.train_button.configure(state=idle_state)
        self.recognize_button.configure(
            text="停止识别" if self.recognizing else "开始识别",
            state=camera_state if idle_state == tk.NORMAL else tk.DISABLED,
        )
        self.stop_button.configure(state=camera_state)

    def _training_done(self, sample_count: int, person_count: int) -> None:
        self.status_var.set(f"模型训练完成：{person_count} 人，{sample_count} 张样本")
        self._refresh_button_states()

    def _training_failed(self, exc: Exception) -> None:
        self.status_var.set("模型训练失败")
        self._refresh_button_states()
        messagebox.showerror("训练失败", str(exc))
