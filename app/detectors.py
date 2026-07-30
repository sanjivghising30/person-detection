from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import DEFAULT_IMAGE_SIZE, DEFAULT_MODEL, MODEL_DIR


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


class PersonDetector(Protocol):
    name: str

    def detect(self, frame: np.ndarray, confidence: float) -> list[Detection]:
        ...


class YOLOPersonDetector:
    """Accurate person-only detector using an Ultralytics YOLO nano model."""

    name = "YOLO"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Run setup_windows.bat first."
            ) from exc

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        local_model = MODEL_DIR / model_name

        # If the model already exists locally, use it. Otherwise Ultralytics
        # downloads the official model on first use and caches it.
        model_source = str(local_model) if local_model.exists() else model_name
        self.model = YOLO(model_source)

    def detect(self, frame: np.ndarray, confidence: float) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            classes=[0],          # COCO class 0 = person
            conf=float(confidence),
            imgsz=DEFAULT_IMAGE_SIZE,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            coords = box.xyxy[0].detach().cpu().tolist()
            score = float(box.conf[0].detach().cpu().item())
            x1, y1, x2, y2 = (int(round(value)) for value in coords)
            detections.append(Detection(x1, y1, x2, y2, score))

        return detections


class HOGPersonDetector:
    """Offline fallback using OpenCV's built-in pedestrian detector."""

    name = "OpenCV HOG"

    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray, confidence: float) -> list[Detection]:
        height, width = frame.shape[:2]
        scale = min(1.0, 900.0 / max(width, height))
        resized = (
            cv2.resize(frame, None, fx=scale, fy=scale)
            if scale < 1.0
            else frame
        )

        boxes, weights = self.hog.detectMultiScale(
            resized,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
        )

        detections: list[Detection] = []
        inverse_scale = 1.0 / scale

        for (x, y, w, h), weight in zip(boxes, weights):
            score = float(weight)
            # HOG scores are not calibrated probabilities. This mapping gives
            # the confidence slider a practical and understandable effect.
            normalized = max(0.0, min(1.0, score / 2.5))
            if normalized < confidence:
                continue

            x1 = int(x * inverse_scale)
            y1 = int(y * inverse_scale)
            x2 = int((x + w) * inverse_scale)
            y2 = int((y + h) * inverse_scale)
            detections.append(Detection(x1, y1, x2, y2, normalized))

        return detections


def create_detector(engine: str) -> PersonDetector:
    if engine == "HOG (offline)":
        return HOGPersonDetector()
    return YOLOPersonDetector()
