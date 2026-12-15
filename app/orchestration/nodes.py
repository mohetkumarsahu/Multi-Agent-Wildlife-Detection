
import json
from pathlib import Path

from app.agents.wildlife_fusion_agent import WildlifeFusionAgent
from app.agents.segmentation_agent import WildlifeSegmentationAgent
from app.agents.tracking_agent import ByteTrackAgent
from app.agents.reid_agent import DINOv2ReIDAgent
from app.agents.behavior_event_agent import WildlifeBehaviorEventAgent
from app.agents.reporting_agent import ReportingAgent


BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "data" / "outputs" / "orchestration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data, filename):
    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)

    return str(path)


def record_error(state, agent_name, error):
    errors = list(state.get("errors", []))

    message = f"{agent_name}: {type(error).__name__}: {error}"

    errors.append(message)

    print(f"[ERROR] {message}")

    executed = list(state.get("agents_executed", []))
    executed.append(agent_name)

    return {
        "current_agent": agent_name,
        "execution_status": "processing",
        "agents_executed": executed,
        "errors": errors,
    }


def validate_input(state):
    print("\n[ORCHESTRATOR] Validating input...")

    path = Path(state.get("input_path", ""))

    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.exists() or not path.is_file():
        return {
            "execution_status": "failed",
            "errors": ["Input file does not exist."],
            "input_path": str(path),
        }

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".webp", ".bmp"
    }

    video_extensions = {
        ".mp4", ".avi", ".mov", ".mkv", ".wmv"
    }

    input_type = state.get("input_type")

    if input_type is None:
        if path.suffix.lower() in image_extensions:
            input_type = "image"
        elif path.suffix.lower() in video_extensions:
            input_type = "video"

    if input_type not in {"image", "video"}:
        return {
            "execution_status": "failed",
            "errors": ["Unsupported input type or extension."],
            "input_path": str(path),
        }

    if input_type == "image":
        from PIL import Image

        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:
            return {
                "execution_status": "failed",
                "errors": [f"Invalid image: {error}"],
                "input_path": str(path),
            }

    else:
        import cv2

        capture = cv2.VideoCapture(str(path))

        if not capture.isOpened():
            capture.release()
            return {
                "execution_status": "failed",
                "errors": ["Unable to open video."],
                "input_path": str(path),
            }

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = capture.get(cv2.CAP_PROP_FPS)

        capture.release()

        if frame_count <= 0 or fps <= 0:
            return {
                "execution_status": "failed",
                "errors": ["Invalid video metadata."],
                "input_path": str(path),
            }

    print(f"[ORCHESTRATOR] Input type: {input_type}")
    print("[ORCHESTRATOR] Input validation successful.")

    return {
        "input_path": str(path),
        "input_type": input_type,
        "execution_status": "processing",
        "current_agent": "input_validation",
        "agents_executed": ["input_validation"],
        "errors": [],
    }


# --------------------------------------------------
# IMAGE PIPELINE
# --------------------------------------------------

def image_fusion_node(state):
    print("\n[AGENT] Wildlife Fusion Agent")

    try:
        agent = WildlifeFusionAgent()

        result = agent.analyze(state["input_path"])

        executed = list(state.get("agents_executed", []))
        executed.append("wildlife_fusion_agent")

        return {
            "fusion_result": result,
            "current_agent": "wildlife_fusion_agent",
            "agents_executed": executed,
        }

    except Exception as error:
        return record_error(
            state, "wildlife_fusion_agent", error
        )


def segmentation_node(state):
    print("\n[AGENT] Wildlife Segmentation Agent")

    try:
        agent = WildlifeSegmentationAgent()

        result = agent.segment(state["input_path"])

        executed = list(state.get("agents_executed", []))
        executed.append("segmentation_agent")

        return {
            "segmentation_result": result,
            "current_agent": "segmentation_agent",
            "agents_executed": executed,
        }

    except Exception as error:
        return record_error(
            state, "segmentation_agent", error
        )


def save_image_result_node(state):
    print("\n[ORCHESTRATOR] Saving image analysis...")

    result = {
        "status": "success" if (
            state.get("fusion_result")
            or state.get("segmentation_result")
        ) else "failed",

        "input": state.get("input_path"),
        "input_type": "image",

        "fusion_analysis": state.get("fusion_result"),
        "segmentation": state.get("segmentation_result"),

        "agents_executed": state.get("agents_executed", []),
        "errors": state.get("errors", []),
    }

    filename = (
        Path(state["input_path"]).stem
        + "_image_pipeline.json"
    )

    output_path = save_json(result, filename)

    return {
        "final_output": output_path,
        "execution_status": result["status"],
        "current_agent": "image_result_saver",
        "agents_executed": (
            state.get("agents_executed", [])
            + ["image_result_saver"]
        ),
    }


# --------------------------------------------------
# VIDEO PIPELINE
# --------------------------------------------------

def tracking_node(state):
    print("\n[AGENT] ByteTrack Agent")

    try:
        agent = ByteTrackAgent()

        result = agent.track_video(state["input_path"])

        filename = (
            Path(state["input_path"]).stem
            + "_tracking.json"
        )

        output_path = save_json(result, filename)

        executed = list(state.get("agents_executed", []))
        executed.append("tracking_agent")

        return {
            "tracking_result": result,
            "tracking_json": output_path,
            "current_agent": "tracking_agent",
            "agents_executed": executed,
        }

    except Exception as error:
        return record_error(state, "tracking_agent", error)


def reid_node(state):
    print("\n[AGENT] DINOv2 Re-ID Agent")

    try:
        agent = DINOv2ReIDAgent()

        result = agent.process_video(state["input_path"])

        filename = (
            Path(state["input_path"]).stem
            + "_reid.json"
        )

        output_path = save_json(result, filename)

        executed = list(state.get("agents_executed", []))
        executed.append("reid_agent")

        return {
            "reid_result": result,
            "reid_json": output_path,
            "current_agent": "reid_agent",
            "agents_executed": executed,
        }

    except Exception as error:
        return record_error(state, "reid_agent", error)


def behavior_node(state):
    print("\n[AGENT] Wildlife Behavior and Event Agent")

    try:
        agent = WildlifeBehaviorEventAgent()

        result = agent.process_video(state["input_path"])

        event_path = result.get("outputs", {}).get(
            "event_report"
        )

        if not event_path or not Path(event_path).exists():
            raise FileNotFoundError(
                "Behavior agent did not create its event report."
            )

        executed = list(state.get("agents_executed", []))
        executed.append("behavior_event_agent")

        return {
            "behavior_result": result,
            "behavior_json": str(event_path),
            "current_agent": "behavior_event_agent",
            "agents_executed": executed,
        }

    except Exception as error:
        return record_error(
            state, "behavior_event_agent", error
        )


def reporting_node(state):
    print("\n[AGENT] Reporting and Alert Agent")

    behavior_json = state.get("behavior_json")

    if not behavior_json:
        return {
            "current_agent": "reporting_agent",
            "execution_status": "partial",
            "errors": (
                state.get("errors", [])
                + ["Reporting skipped: behavior event report unavailable."]
            ),
        }

    try:
        agent = ReportingAgent()

        result = agent.run(behavior_json)

        executed = list(state.get("agents_executed", []))
        executed.append("reporting_agent")

        report_path = (
            Path("data/outputs/reports")
            / (
                Path(state["input_path"]).stem
                + "_report.html"
            )
        )

        return {
            "reporting_result": result,
            "final_output": str(report_path),
            "current_agent": "reporting_agent",
            "execution_status": (
                "partial" if state.get("errors") else "success"
            ),
            "agents_executed": executed,
        }

    except Exception as error:
        return record_error(
            state, "reporting_agent", error
        )
