
from pathlib import Path
from ultralytics import YOLO

MODEL_DIR = Path(
    r"C:\Users\mohet\OneDrive\Desktop\Wildlife\backend\models\wildlife"
)

IMAGE_PATH = Path("data/test_elephant.jpg")

MODELS = [
    "best_run1.pt",
    "best_run2.pt",
    "elephant_segmentation_v1_best.pt"
]


def inspect_model(filename):
    model_path = MODEL_DIR / filename

    print("\n" + "=" * 60)
    print(f"MODEL: {filename}")
    print("=" * 60)

    if not model_path.exists():
        print("Model not found")
        return

    try:
        model = YOLO(str(model_path))

        print("Task:", model.task)
        print("Classes:", model.names)

        if not IMAGE_PATH.exists():
            print("Test image not found")
            return

        results = model.predict(
            source=str(IMAGE_PATH),
            conf=0.25,
            verbose=False
        )

        for result in results:
            if result.boxes is None:
                print("No bounding boxes returned")
                continue

            print("Detection count:", len(result.boxes))

            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                bbox = box.xyxy[0].tolist()

                print({
                    "class": model.names[class_id],
                    "confidence": round(confidence, 4),
                    "bbox": [round(x, 2) for x in bbox]
                })

    except Exception as error:
        print("ERROR:", str(error))


if __name__ == "__main__":
    for filename in MODELS:
        inspect_model(filename)
