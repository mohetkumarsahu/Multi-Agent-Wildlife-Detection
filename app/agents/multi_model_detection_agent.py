
from pathlib import Path

from ultralytics import YOLO


class MultiModelDetectionAgent:

    def __init__(
        self,
        general_model_path=None,
        leopard_model_path=None,
        confidence=0.60,
        image_size=640,
        wolf_model_path=None,
        dog_model_path=None
    ):
        project_root = Path(__file__).resolve().parents[2]

        self.general_model_path = Path(
            general_model_path
            or project_root /"models" / "detection"/"yolo26n.pt"
        )

        self.leopard_model_path = Path(
            leopard_model_path
            or project_root / "models" / "detection" / "leopard_detection.pt"
        )

        self.wolf_model_path = Path(
            wolf_model_path
            or project_root / "models" / "detection" / "wolf.pt"
        )

        self.dog_model_path = Path(
            dog_model_path
            or project_root / "models" / "detection" / "dog.pt"
        )

        self.confidence = confidence
        self.image_size = image_size

        if not self.general_model_path.exists():
            raise FileNotFoundError(
                f"General wildlife model not found: {self.general_model_path}"
            )

        if not self.leopard_model_path.exists():
            raise FileNotFoundError(
                f"Leopard model not found: {self.leopard_model_path}"
            )

        if not self.wolf_model_path.exists():
            raise FileNotFoundError(
                f"Wolf model not found: {self.wolf_model_path}"
            )

        if not self.dog_model_path.exists():
            raise FileNotFoundError(
                f"Dog model not found: {self.dog_model_path}"
            )

        print("Loading general wildlife model...")
        self.general_model = YOLO(str(self.general_model_path))

        print("Loading leopard model...")
        self.leopard_model = YOLO(str(self.leopard_model_path))

        print("Loading wolf model...")
        self.wolf_model = YOLO(str(self.wolf_model_path))

        print("Loading dog model...")
        self.dog_model = YOLO(str(self.dog_model_path))

        print("All detection models loaded successfully.")

    def _run_model(self, model, image_path, model_name):

        results = model.predict(
            source=str(image_path),
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                bbox = box.xyxy[0].tolist()

                class_name = model.names[class_id]

                detections.append({
                    "class_id": class_id,
                    "class_name": str(class_name).lower(),
                    "confidence": round(confidence, 4),
                    "bbox": [round(float(value), 2) for value in bbox],
                    "source_model": model_name
                })

        return detections

    
    def detect(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Input image not found: {image_path}"
            )

        general_detections = self._run_model(
            self.general_model,
            image_path,
            "general_wildlife"
        )

        leopard_detections = self._run_model(
            self.leopard_model,
            image_path,
            "leopard"
        )

        wolf_detections = self._run_model(
            self.wolf_model,
            image_path,
            "wolf"
        )

        dog_detections = self._run_model(
            self.dog_model,
            image_path,
            "dog"
        )

        all_detections = (
            general_detections
            + leopard_detections
            + wolf_detections
            + dog_detections
        )

        # Remove cross-model duplicate detections
        final_detections = self.suppress_duplicates(
            all_detections,
            iou_threshold=0.60
        )

        final_detections.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        species_counts = {}

        for detection in final_detections:

            species = detection["class_name"]

            species_counts[species] = (
                species_counts.get(species, 0) + 1
            )

        return {
            "model": "multi_model_detection",
            "task": "detect",
            "total_detections": len(final_detections),
            "species_counts": species_counts,
            "detections": final_detections
        }


    @staticmethod
    def calculate_iou(box1, box2):

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])

        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        area1 = (
            max(0, box1[2] - box1[0]) *
            max(0, box1[3] - box1[1])
        )

        area2 = (
            max(0, box2[2] - box2[0]) *
            max(0, box2[3] - box2[1])
        )

        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def suppress_duplicates(self, detections, iou_threshold=0.60):

        detections = sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True
        )

        kept = []

        for detection in detections:

            duplicate = False

            for existing in kept:

                # Suppress only cross-model overlapping boxes
                if detection["source_model"] == existing["source_model"]:
                    continue

                iou = self.calculate_iou(
                    detection["bbox"],
                    existing["bbox"]
                )

                if iou >= iou_threshold:

                    # Do not suppress different species
                    if detection["class_name"] == existing["class_name"]:
                        duplicate = True
                        break

            if not duplicate:
                kept.append(detection)

        return kept
