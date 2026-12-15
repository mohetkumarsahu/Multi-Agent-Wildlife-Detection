
from ultralytics import YOLO

model = YOLO("models/detection/leopard_detection.pt")

print("Model classes:", model.names)

results = model.predict(
    source="data/eleleo.mp4",
    conf=0.10,
    imgsz=1280,
    save=True,
    project="data/outputs",
    name="leopard_high_resolution_test",
    verbose=True
)

total = sum(
    len(result.boxes) if result.boxes is not None else 0
    for result in results
)

print("Total leopard detections:", total)
print("Leopard detection test completed.")
