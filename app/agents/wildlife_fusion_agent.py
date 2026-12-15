
from app.agents.yolo_detection_agent import YOLODetectionAgent
from app.agents.gemini_vision_agent import GeminiVisionAgent


class WildlifeFusionAgent:

    def __init__(self):
        self.yolo_agent = YOLODetectionAgent()
        self.gemini_agent = GeminiVisionAgent()

    def analyze(self, image_path):

        yolo_result = self.yolo_agent.detect(image_path)

        gemini_result = self.gemini_agent.analyze_image(
            image_path
        )

        assessment = gemini_result["assessment"]

        species_results = []

        for species, count in yolo_result["species_counts"].items():

            matching_observations = [
                animal
                for animal in assessment["animals"]
                if animal["species"].lower() == species.lower()
            ]

            species_results.append({
                "species": species,
                "detected_count": count,
                "detection_source": "YOLO",
                "visual_observations": matching_observations
            })

        return {
            "status": "success",
            "image": str(image_path),
            "models": {
                "detection": yolo_result["model"],
                "vision": gemini_result["model_used"]
            },
            "scene_summary": assessment["scene_summary"],
            "total_detected_animals": yolo_result["total_detections"],
            "species": species_results,
            "detections": yolo_result["detections"],
            "environment": assessment["environment"],
            "possible_risks": assessment["possible_risks"],
            "limitations": assessment["limitations"]
        }