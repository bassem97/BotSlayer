"""Hand / next-card recognition with a YOLO classification model."""
from pathlib import Path


class CardDetector:
    def __init__(self, model_path, min_conf=0.6):
        self.model = None
        if Path(model_path).exists():
            from ultralytics import YOLO

            self.model = YOLO(model_path)
        self.min_conf = min_conf

    def predict(self, crops):
        """[BGR crop, ...] -> [(top class name, confidence), ...], "empty" included. No model: (None, 0.0)."""
        if self.model is None or not crops:
            return [(None, 0.0)] * len(crops)
        return [(r.names[r.probs.top1], float(r.probs.top1conf)) for r in self.model.predict(crops, verbose=False)]

    def classify(self, crops):
        """[BGR crop, ...] -> [(card name or None, confidence), ...]. None = unsure, empty slot, or no model yet."""
        return [(label if conf >= self.min_conf and label != "empty" else None, conf)
                for label, conf in self.predict(crops)]
