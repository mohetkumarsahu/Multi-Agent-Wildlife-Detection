
from pathlib import Path

from ultralytics import YOLO

from app.config import (
    YOLO_MODEL_PATH,
    YOLO_CONFIDENCE,
    DEVICE
)


class YOLODetectionAgent:

    def __init__(self, model_path=None):
        self.model_path = Path(
            model_path or YOLO_MODEL_PATH
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        if self.model.task != "detect":
            raise ValueError(
                "Expected an object detection model"
            )

        self.class_names = self.model.names

    def detect(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        results = self.model.predict(
            source=str(image_path),
            conf=YOLO_CONFIDENCE,
            device=DEVICE,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                bbox = box.xyxy[0].tolist()

                detections.append({
                    "class_id": class_id,
                    "class_name": self.class_names[class_id],
                    "confidence": round(confidence, 4),
                    "bbox": [
                        round(float(value), 2)
                        for value in bbox
                    ]
                })

        counts = {}

        for detection in detections:
            species = detection["class_name"]
            counts[species] = counts.get(species, 0) + 1

        return {
            "model": self.model_path.name,
            "task": "detect",
            "total_detections": len(detections),
            "species_counts": counts,
            "detections": detections
        }
