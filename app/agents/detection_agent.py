from ultralytics import YOLO


class DetectionAgent:

    def __init__(self, model_path):

        self.model = YOLO(model_path)

        print("[DETECTION AGENT] Model loaded.")

    def run(self, state: dict) -> dict:

        image_path = state.get("image_path")

        if not image_path:
            return {
                "execution_status": "failed",
                "errors": ["Image path missing."]
            }

        results = self.model.predict(
            source=image_path,
            conf=0.35,
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                detections.append({
                    "class": self.model.names[
                        int(box.cls[0])
                    ],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist()
                })

        return {
            "current_agent": "detection_agent",
            "detections": detections,
            "execution_status": "processing",
            "agents_executed": (
                state.get("agents_executed", [])
                + ["detection_agent"]
            )
        }