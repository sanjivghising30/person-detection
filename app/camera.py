from __future__ import annotations

import os
import platform
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    SNAPSHOT_DIR,
    VIDEO_DIR,
)
from .detectors import Detection, create_detector


@dataclass
class FramePacket:
    frame_rgb: np.ndarray
    person_count: int
    fps: float
    detector_name: str
    recording: bool


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera_index: int,
        engine: str,
        confidence: float,
        frame_queue: queue.Queue,
        status_queue: queue.Queue,
    ) -> None:
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.engine = engine
        self._confidence = float(confidence)
        self._settings_lock = threading.Lock()
        self.frame_queue = frame_queue
        self.status_queue = status_queue

        self.stop_event = threading.Event()
        self.snapshot_event = threading.Event()
        self.recording_event = threading.Event()

        self.capture: cv2.VideoCapture | None = None
        self.writer: cv2.VideoWriter | None = None
        self.recording_path: Path | None = None

    def stop(self) -> None:
        self.stop_event.set()

    def request_snapshot(self) -> None:
        self.snapshot_event.set()

    def set_confidence(self, confidence: float) -> None:
        with self._settings_lock:
            self._confidence = float(confidence)

    def get_confidence(self) -> float:
        with self._settings_lock:
            return self._confidence

    def set_recording(self, enabled: bool) -> None:
        if enabled:
            self.recording_event.set()
        else:
            self.recording_event.clear()

    def _status(self, level: str, message: str) -> None:
        try:
            self.status_queue.put_nowait((level, message))
        except queue.Full:
            try:
                self.status_queue.get_nowait()
                self.status_queue.put_nowait((level, message))
            except queue.Empty:
                pass

    def _open_camera(self) -> cv2.VideoCapture:
        attempts: list[tuple[int | None, str]] = []

        if platform.system() == "Windows":
            attempts.extend(
                [
                    (cv2.CAP_DSHOW, "DirectShow"),
                    (cv2.CAP_MSMF, "Media Foundation"),
                ]
            )
        attempts.append((None, "default"))

        for backend, backend_name in attempts:
            capture = (
                cv2.VideoCapture(self.camera_index, backend)
                if backend is not None
                else cv2.VideoCapture(self.camera_index)
            )
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, DEFAULT_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_HEIGHT)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._status("info", f"Camera opened with {backend_name} backend.")
                return capture
            capture.release()

        raise RuntimeError(
            "Could not open the camera. Close other camera apps, check Windows "
            "camera permission, or try camera index 1."
        )

    @staticmethod
    def _draw_detections(
        frame: np.ndarray,
        detections: list[Detection],
        fps: float,
        detector_name: str,
        recording: bool,
    ) -> np.ndarray:
        annotated = frame.copy()
        height, width = annotated.shape[:2]

        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (width, 72), (15, 20, 28), -1)
        cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

        for detection in detections:
            x1 = max(0, min(width - 1, detection.x1))
            y1 = max(0, min(height - 1, detection.y1))
            x2 = max(0, min(width - 1, detection.x2))
            y2 = max(0, min(height - 1, detection.y2))

            color = (100, 220, 150)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"Person {detection.confidence:.0%}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_top = max(0, y1 - text_h - baseline - 8)
            cv2.rectangle(
                annotated,
                (x1, label_top),
                (min(width - 1, x1 + text_w + 12), y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 6, y1 - baseline - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (10, 20, 18),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            annotated,
            f"Persons: {len(detections)}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (235, 245, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"{detector_name}  |  {fps:.1f} FPS",
            (18, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (170, 185, 200),
            1,
            cv2.LINE_AA,
        )

        if recording:
            cv2.circle(annotated, (width - 102, 30), 8, (70, 70, 245), -1)
            cv2.putText(
                annotated,
                "REC",
                (width - 84, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (235, 240, 250),
                2,
                cv2.LINE_AA,
            )

        if detections:
            cv2.rectangle(annotated, (0, 0), (width - 1, height - 1), (70, 210, 140), 3)

        return annotated

    def _start_writer(self, frame: np.ndarray, fps: float) -> None:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.recording_path = VIDEO_DIR / f"person_detection_{timestamp}.mp4"

        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        safe_fps = min(30.0, max(10.0, fps if fps > 1 else 20.0))
        writer = cv2.VideoWriter(
            str(self.recording_path),
            fourcc,
            safe_fps,
            (width, height),
        )

        if not writer.isOpened():
            self.recording_path = VIDEO_DIR / f"person_detection_{timestamp}.avi"
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(
                str(self.recording_path),
                fourcc,
                safe_fps,
                (width, height),
            )

        if not writer.isOpened():
            writer.release()
            self.recording_path = None
            self.recording_event.clear()
            raise RuntimeError("Could not start video recording on this system.")

        self.writer = writer
        self._status("success", f"Recording started: {self.recording_path.name}")

    def _stop_writer(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            if self.recording_path:
                self._status("success", f"Recording saved: {self.recording_path.name}")
        self.recording_path = None

    def _save_snapshot(self, frame: np.ndarray) -> None:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = SNAPSHOT_DIR / f"snapshot_{timestamp}.png"
        if cv2.imwrite(str(path), frame):
            self._status("success", f"Snapshot saved: {path.name}")
        else:
            self._status("error", "Snapshot could not be saved.")

    def _push_frame(self, packet: FramePacket) -> None:
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.frame_queue.put_nowait(packet)
        except queue.Full:
            pass

    def run(self) -> None:
        try:
            self._status("info", f"Loading {self.engine} detector...")
            detector = create_detector(self.engine)
            self._status("success", f"{detector.name} detector ready.")

            self.capture = self._open_camera()
            self._status("success", "Live detection started.")

            last_time = time.perf_counter()
            smoothed_fps = 0.0
            read_failures = 0

            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok or frame is None:
                    read_failures += 1
                    if read_failures > 20:
                        raise RuntimeError(
                            "The camera stopped returning frames. Reconnect it and try again."
                        )
                    time.sleep(0.03)
                    continue
                read_failures = 0

                confidence = self.get_confidence()
                detections = detector.detect(frame, confidence)

                now = time.perf_counter()
                instantaneous_fps = 1.0 / max(now - last_time, 1e-6)
                last_time = now
                smoothed_fps = (
                    instantaneous_fps
                    if smoothed_fps == 0
                    else 0.90 * smoothed_fps + 0.10 * instantaneous_fps
                )

                wants_recording = self.recording_event.is_set()
                if wants_recording and self.writer is None:
                    try:
                        self._start_writer(frame, smoothed_fps)
                    except RuntimeError as exc:
                        self._status("error", str(exc))
                elif not wants_recording and self.writer is not None:
                    self._stop_writer()

                annotated = self._draw_detections(
                    frame,
                    detections,
                    smoothed_fps,
                    detector.name,
                    self.writer is not None,
                )

                if self.snapshot_event.is_set():
                    self.snapshot_event.clear()
                    self._save_snapshot(annotated)

                if self.writer is not None:
                    self.writer.write(annotated)

                frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self._push_frame(
                    FramePacket(
                        frame_rgb=frame_rgb,
                        person_count=len(detections),
                        fps=smoothed_fps,
                        detector_name=detector.name,
                        recording=self.writer is not None,
                    )
                )

        except Exception as exc:
            self._status("error", str(exc))
        finally:
            self._stop_writer()
            if self.capture is not None:
                self.capture.release()
                self.capture = None
            self._status("info", "Camera stopped.")
