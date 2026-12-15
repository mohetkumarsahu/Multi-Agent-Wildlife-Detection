import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def resolve_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

GEMINI_FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL",
    "gemini-2.5-flash"
)

YOLO_MODEL_PATH = resolve_path(
    os.getenv(
        "YOLO_MODEL_PATH",
        "models/detection/yolo26n.pt"
    )
)

SEGMENTATION_MODEL_PATH = resolve_path(
    os.getenv(
        "SEGMENTATION_MODEL_PATH",
        "models/elephant_segmentation_v1_best.pt"
    )
)

YOLO_CONFIDENCE = float(
    os.getenv("YOLO_CONFIDENCE", "0.25")
)

UPLOAD_DIR = resolve_path(
    os.getenv("UPLOAD_DIR", "data/uploads")
)

DEVICE = os.getenv("DEVICE", "cpu")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
