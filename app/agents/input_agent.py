
from pathlib import Path
from PIL import Image
import cv2


def input_agent(state: dict) -> dict:

    print("[INPUT AGENT] Validating input...")

    input_type = state.get("input_type")

    if input_type == "image":

        path = Path(state.get("image_path", ""))

        if not path.exists():
            return {
                "execution_status": "failed",
                "errors": ["Image file does not exist."]
            }

        try:
            with Image.open(path) as image:
                image.verify()

        except Exception as error:
            return {
                "execution_status": "failed",
                "errors": [str(error)]
            }

    elif input_type == "video":

        path = Path(state.get("video_path", ""))

        if not path.exists():
            return {
                "execution_status": "failed",
                "errors": ["Video file does not exist."]
            }

        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            return {
                "execution_status": "failed",
                "errors": ["Unable to open video."]
            }

        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        cap.release()

        if frame_count <= 0 or fps <= 0:
            return {
                "execution_status": "failed",
                "errors": ["Invalid video metadata."]
            }

    else:

        return {
            "execution_status": "failed",
            "errors": ["Unsupported input type."]
        }

    print("[INPUT AGENT] Validation successful.")

    return {
        "current_agent": "input_agent",
        "execution_status": "processing",
        "agents_executed": ["input_agent"]
    }
