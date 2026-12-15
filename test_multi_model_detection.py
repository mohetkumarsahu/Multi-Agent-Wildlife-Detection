
from pathlib import Path
from pprint import pprint

import cv2

from app.agents.multi_model_detection_agent import (
    MultiModelDetectionAgent
)

# Initialize agent
agent = MultiModelDetectionAgent()

# Input image
IMAGE_PATH = Path("data/eleleo.jpg")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Run multi-model detection
result = agent.detect(IMAGE_PATH)

print("\n========== MULTI-MODEL DETECTION ==========")
pprint(result)

# Load original image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Unable to read input image.")

# Draw detections
for detection in result["detections"]:

    x1, y1, x2, y2 = map(int, detection["bbox"])

    label = (
        f'{detection["class_name"]} '
        f'{detection["confidence"]:.2f}'
    )

    color = (
        (0, 255, 0)
        if detection["source_model"] == "general_wildlife"
        else (255, 0, 0)
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

# Save output in project root
OUTPUT_PATH = (
    Path(__file__).resolve().parent /
    "multi_model_detection_output.jpg"
)

success = cv2.imwrite(str(OUTPUT_PATH), image)

if not success:
    raise RuntimeError("Failed to save annotated image.")

print("\n========== DETECTION SUMMARY ==========")
print("Species:", result["species_counts"])
print("Total detections:", result["total_detections"])
print("Output:", OUTPUT_PATH)
