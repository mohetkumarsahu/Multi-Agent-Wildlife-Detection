
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import (
    SEGMENTATION_MODEL_PATH,
    YOLO_CONFIDENCE,
    DEVICE
)


class WildlifeSegmentationAgent:

    def __init__(self, model_path=None):

        self.model_path = Path(
            model_path or SEGMENTATION_MODEL_PATH
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Segmentation model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        if self.model.task != "segment":
            raise ValueError(
                "Expected a YOLO segmentation model"
            )

        self.class_names = self.model.names

        self.output_dir = Path("data/outputs/segmentation")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def segment(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError("Unable to read input image")

        height, width = image.shape[:2]

        results = self.model.predict(
            source=str(image_path),
            conf=YOLO_CONFIDENCE,
            device=DEVICE,
            retina_masks=True,
            verbose=False
        )

        if not results:
            raise RuntimeError("Segmentation returned no results")

        result = results[0]

        detections = []
        overlay = image.copy()

        if result.masks is None:
            return {
                "model": self.model_path.name,
                "total_segments": 0,
                "detections": [],
                "overlay_path": None
            }

        masks = result.masks.data.cpu().numpy()

        boxes = result.boxes

        for index, raw_mask in enumerate(masks):

            mask = cv2.resize(
                raw_mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

            binary_mask = (mask > 0.5).astype(np.uint8)

            class_id = int(boxes.cls[index].item())
            confidence = float(boxes.conf[index].item())

            class_name = self.class_names[class_id]

            bbox = boxes.xyxy[index].cpu().tolist()

            pixel_area = int(binary_mask.sum())

            mask_filename = (
                f"{image_path.stem}_mask_{index + 1}.png"
            )

            mask_path = self.output_dir / mask_filename

            cv2.imwrite(
                str(mask_path),
                binary_mask * 255
            )

            overlay[binary_mask == 1] = (
                0.5 * overlay[binary_mask == 1] +
                0.5 * np.array([0, 255, 0])
            ).astype(np.uint8)

            detections.append({
                "segment_id": index + 1,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "bbox": [
                    round(float(value), 2)
                    for value in bbox
                ],
                "mask_area_pixels": pixel_area,
                "mask_area_percentage": round(
                    pixel_area / (height * width) * 100,
                    3
                ),
                "mask_path": str(mask_path)
            })

        overlay_path = self.output_dir / (
            f"{image_path.stem}_segmentation_overlay.jpg"
        )

        cv2.imwrite(str(overlay_path), overlay)

        return {
            "model": self.model_path.name,
            "task": "segment",
            "total_segments": len(detections),
            "detections": detections,
            "overlay_path": str(overlay_path)
        }