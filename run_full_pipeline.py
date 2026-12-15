
import argparse
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from app.agents.tracking_agent import ByteTrackAgent
from app.agents.behavior_video_renderer import (
    WildlifeBehaviorVideoRenderer,
)
from app.agents.reporting_agent import ReportingAgent

from app.config import (
    YOLO_MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
    GOOGLE_API_KEY,
)


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "data" / "outputs" / "full_pipeline"


def json_converter(value):
    """Convert NumPy and Path values into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=json_converter,
        )

    return str(path.resolve())


def log_stage(name):
    print("\n" + "=" * 65)
    print(f"STAGE: {name}")
    print("=" * 65)


def extract_sample_frames(video_path, output_dir, interval_seconds=5):
    """Extract representative frames for image-based agents."""
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 25.0

    total_seconds = frame_count / fps
    interval_frames = max(1, int(fps * interval_seconds))

    samples = []
    frame_index = 0
    sample_number = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % interval_frames == 0:
                sample_number += 1

                frame_path = output_dir / (
                    f"sample_{sample_number:04d}.jpg"
                )

                if not cv2.imwrite(str(frame_path), frame):
                    raise RuntimeError(
                        f"Could not save sampled frame: {frame_path}"
                    )

                samples.append({
                    "frame": frame_index,
                    "timestamp_seconds": round(frame_index / fps, 2),
                    "image_path": str(frame_path.resolve()),
                })

            frame_index += 1

    finally:
        capture.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": round(total_seconds, 2),
        "samples": samples,
    }


def run_optional_image_agents(samples, run_dir):
    """Run segmentation and fusion when their dependencies exist."""
    results = {
        "segmentation": {
            "status": "skipped",
            "reason": "Segmentation model unavailable.",
            "processed_frames": 0,
        },
        "fusion": {
            "status": "skipped",
            "reason": "Fusion dependencies unavailable.",
            "processed_frames": 0,
        },
    }

    # ---------------- SEGMENTATION ----------------

    log_stage("SEGMENTATION")

    if SEGMENTATION_MODEL_PATH.exists():
        try:
            from app.agents.segmentation_agent import (
                WildlifeSegmentationAgent,
            )

            agent = WildlifeSegmentationAgent()

            segmentation_dir = run_dir / "segmentation"
            segmentation_dir.mkdir(parents=True, exist_ok=True)

            frame_results = []

            for sample in samples:
                try:
                    result = agent.segment(sample["image_path"])

                    frame_results.append({
                        "frame": sample["frame"],
                        "timestamp_seconds": sample["timestamp_seconds"],
                        "result": result,
                    })

                except Exception as error:
                    frame_results.append({
                        "frame": sample["frame"],
                        "error": str(error),
                    })

            successful = sum(
                1 for item in frame_results if "result" in item
            )

            path = save_json(
                frame_results,
                segmentation_dir / "segmentation_results.json",
            )

            results["segmentation"] = {
                "status": "success" if successful else "failed",
                "processed_frames": successful,
                "total_sampled_frames": len(samples),
                "results_path": path,
            }

        except Exception as error:
            results["segmentation"] = {
                "status": "failed",
                "reason": str(error),
            }
    else:
        print(
            "[SKIPPED] Segmentation model not found:",
            SEGMENTATION_MODEL_PATH,
        )

    # ---------------- FUSION ----------------

    log_stage("WILDLIFE FUSION")

    if YOLO_MODEL_PATH.exists() and GOOGLE_API_KEY:
        try:
            from app.agents.wildlife_fusion_agent import (
                WildlifeFusionAgent,
            )

            agent = WildlifeFusionAgent()

            fusion_dir = run_dir / "fusion"
            fusion_dir.mkdir(parents=True, exist_ok=True)

            frame_results = []

            for sample in samples:
                try:
                    result = agent.analyze(sample["image_path"])

                    frame_results.append({
                        "frame": sample["frame"],
                        "timestamp_seconds": sample["timestamp_seconds"],
                        "result": result,
                    })

                except Exception as error:
                    frame_results.append({
                        "frame": sample["frame"],
                        "error": str(error),
                    })

            successful = sum(
                1 for item in frame_results if "result" in item
            )

            path = save_json(
                frame_results,
                fusion_dir / "fusion_results.json",
            )

            results["fusion"] = {
                "status": "success" if successful else "failed",
                "processed_frames": successful,
                "total_sampled_frames": len(samples),
                "results_path": path,
            }

        except Exception as error:
            results["fusion"] = {
                "status": "failed",
                "reason": str(error),
            }
    else:
        reasons = []

        if not YOLO_MODEL_PATH.exists():
            reasons.append(f"Detection model missing: {YOLO_MODEL_PATH}")

        if not GOOGLE_API_KEY:
            reasons.append("GOOGLE_API_KEY is not configured.")

        results["fusion"]["reason"] = " ".join(reasons)
        print("[SKIPPED]", results["fusion"]["reason"])

    return results


def run_pipeline(video_path, interval_seconds=5, open_video=False):
    video_path = Path(video_path)

    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path

    video_path = video_path.resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    run_dir = OUTPUT_ROOT / video_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "video": str(video_path),
        "status": "running",
        "stages": {},
        "errors": [],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    overall_start = time.perf_counter()

    # =====================================================
    # STAGE 1: INPUT AND VIDEO METADATA
    # =====================================================

    log_stage("INPUT VALIDATION")

    start = time.perf_counter()

    samples_info = extract_sample_frames(
        video_path,
        run_dir / "sampled_frames",
        interval_seconds=interval_seconds,
    )

    summary["video_info"] = {
        "fps": samples_info["fps"],
        "frame_count": samples_info["frame_count"],
        "duration_seconds": samples_info["duration_seconds"],
        "sampled_frames": len(samples_info["samples"]),
    }

    summary["stages"]["input"] = {
        "status": "success",
        "execution_seconds": round(time.perf_counter() - start, 2),
    }

    print(json.dumps(summary["video_info"], indent=4))

    # =====================================================
    # STAGE 2: BYTE TRACK + INTEGRATED DINOv2 RE-ID
    # =====================================================

    log_stage("MULTI-MODEL TRACKING + DINOv2 RE-ID")

    start = time.perf_counter()

    tracking_json = run_dir / "tracking" / "tracking_results.json"
    tracking_json.parent.mkdir(parents=True, exist_ok=True)

    try:
        tracking_agent = ByteTrackAgent()

        tracking_result = tracking_agent.track_video(
            str(video_path)
        )

        tracking_path = save_json(
            tracking_result,
            tracking_json,
        )

        summary["stages"]["tracking_reid"] = {
            "status": "success",
            "execution_seconds": round(
                time.perf_counter() - start, 2
            ),
            "tracking_json": tracking_path,
            "reid_diagnostics": tracking_result.get(
                "reid_diagnostics", {}
            ),
            "tracking_summary": tracking_result.get(
                "summary", {}
            ),
            "tracker_video": tracking_result.get("output_video"),
        }

    except Exception as error:
        summary["stages"]["tracking_reid"] = {
            "status": "failed",
            "reason": str(error),
            "traceback": traceback.format_exc(),
        }

        summary["errors"].append(
            f"Tracking/Re-ID failed: {error}"
        )

        summary["status"] = "failed"
        summary["execution_seconds"] = round(
            time.perf_counter() - overall_start, 2
        )

        save_json(summary, run_dir / "pipeline_summary.json")
        raise

    # =====================================================
    # STAGE 3: IMAGE-BASED AGENTS ON SAMPLED FRAMES
    # =====================================================

    optional_results = run_optional_image_agents(
        samples_info["samples"],
        run_dir,
    )

    summary["stages"].update(optional_results)

    # =====================================================
    # STAGE 4: ACTIVITY + ANOMALY + PROXIMITY ANALYSIS
    # =====================================================

    log_stage("ACTIVITY RECOGNITION AND BEHAVIOR VIDEO")

    start = time.perf_counter()

    try:
        final_video = (
            run_dir / "videos" / "eleleo_behavior_annotated.mp4"
        )
        final_video.parent.mkdir(parents=True, exist_ok=True)

        renderer = WildlifeBehaviorVideoRenderer()

        render_result = renderer.run_pipeline(
            video_path=str(video_path),
            tracking_json_path=str(tracking_json),
            output_path=str(final_video),
        )

        summary["stages"]["activity_recognition"] = {
            "status": "success",
            "execution_seconds": round(
                time.perf_counter() - start, 2
            ),
            "activity_report": render_result.get("report_path"),
            "activity_summary": render_result.get("summary", {}),
            "annotated_video": render_result.get("video_output"),
        }

    except Exception as error:
        summary["stages"]["activity_recognition"] = {
            "status": "failed",
            "reason": str(error),
            "traceback": traceback.format_exc(),
        }

        summary["errors"].append(
            f"Activity/video rendering failed: {error}"
        )

        summary["status"] = "partial"
        summary["execution_seconds"] = round(
            time.perf_counter() - overall_start, 2
        )

        save_json(summary, run_dir / "pipeline_summary.json")
        raise

    # =====================================================
    # STAGE 5: REPORTING
    # =====================================================

    log_stage("REPORTING AND ALERTS")

    start = time.perf_counter()

    try:
        activity_report = render_result.get("report_path")

        if not activity_report or not Path(activity_report).exists():
            raise FileNotFoundError(
                "Activity report was not generated."
            )

        reporting_agent = ReportingAgent(
            output_dir=str(run_dir / "reports")
        )

        report_result = reporting_agent.run(activity_report)

        summary["stages"]["reporting"] = {
            "status": "success",
            "execution_seconds": round(
                time.perf_counter() - start, 2
            ),
            "summary": report_result,
        }

    except Exception as error:
        summary["stages"]["reporting"] = {
            "status": "failed",
            "reason": str(error),
            "traceback": traceback.format_exc(),
        }

        summary["errors"].append(
            f"Reporting failed: {error}"
        )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    statuses = [
        stage.get("status")
        for stage in summary["stages"].values()
    ]

    if all(status == "success" for status in statuses):
        summary["status"] = "success"
    elif any(status == "failed" for status in statuses):
        summary["status"] = "partial"
    else:
        summary["status"] = "success"

    summary["execution_seconds"] = round(
        time.perf_counter() - overall_start, 2
    )

    summary["completed_at"] = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    summary_path = save_json(
        summary,
        run_dir / "pipeline_summary.json",
    )

    log_stage("PIPELINE COMPLETED")

    print(json.dumps({
        "status": summary["status"],
        "execution_seconds": summary["execution_seconds"],
        "summary": summary_path,
    }, indent=4))

    print("\nGenerated output directory:")
    print(run_dir.resolve())

    if open_video and summary["stages"].get(
        "activity_recognition", {}
    ).get("status") == "success":
        import os

        if os.name == "nt":
            os.startfile(str(final_video.resolve()))

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Complete wildlife multi-agent video pipeline"
    )

    parser.add_argument(
        "--video",
        default="data/eleleo.mp4",
        help="Input video path",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=5,
        help="Seconds between sampled frames for image agents",
    )

    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the final annotated video on Windows",
    )

    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        interval_seconds=args.interval,
        open_video=args.open,
    )


if __name__ == "__main__":
    main()
