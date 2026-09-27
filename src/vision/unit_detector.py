"""Troop detection on the arena with a YOLO detection model."""
from pathlib import Path

import supervision as sv


class UnitDetector:
    def __init__(self, model_path, min_conf=0.35):
        self.model = None
        if Path(model_path).exists():
            from ultralytics import YOLO

            self.model = YOLO(model_path)
        self.min_conf = min_conf

    @property
    def names(self):
        return self.model.names if self.model else {}

    def detect(self, frame):
        """BGR frame -> sv.Detections (pixel xyxy, class_id, confidence). Empty until a model is trained."""
        if self.model is None:
            return sv.Detections.empty()
        return sv.Detections.from_ultralytics(self.model.predict(frame, conf=self.min_conf, verbose=False)[0])
