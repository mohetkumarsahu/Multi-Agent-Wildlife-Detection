
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2

from app.agents.activity_recognition_agent import (
    WildlifeActivityRecognitionAgent,
)


class WildlifeBehaviorVideoRenderer:

    def __init__(
        self,
        output_dir="data/outputs/behavior",
        show_confidence=True,
        show_speed=True,
        show_anomalies=True,
        show_human_proximity=True,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.show_confidence = show_confidence
        self.show_speed = show_speed
        self.show_anomalies = show_anomalies
        self.show_human_proximity = show_human_proximity

        self.activity_colors = {
            "stationary": (180, 180, 180),
            "walking": (0, 200, 255),
            "running": (0, 0, 255),
            "unknown": (150, 150, 150),
        }

        self.risk_colors = {
            "high": (0, 0, 255),
            "medium": (0, 165, 255),
            "low": (0, 220, 255),
            "distant": (0, 200, 0),
        }

        print("Wildlife Behavior Video Renderer initialized.")

    # ---------------------------------------------------------
    # UTILITIES
    # ---------------------------------------------------------

    @staticmethod
    def load_json(path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def animal_color(animal_id):
        value = sum(
            (index + 1) * ord(char)
            for index, char in enumerate(str(animal_id))
        )

        return (
            60 + value % 196,
            60 + (value * 3) % 196,
            60 + (value * 7) % 196,
        )

    @staticmethod
    def draw_text(
        frame,
        text,
        position,
        color=(255, 255, 255),
        scale=0.55,
        thickness=1,
        background=(25, 25, 25),
    ):
        x, y = position

        font = cv2.FONT_HERSHEY_SIMPLEX

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                str(text),
                font,
                scale,
                thickness,
            )
        )

        x = max(0, x)
        y = max(text_height + baseline, y)

        cv2.rectangle(
            frame,
            (x, y - text_height - baseline - 5),
            (x + text_width + 8, y + 3),
            background,
            -1,
        )

        cv2.putText(
            frame,
            str(text),
            (x + 4, y - 2),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def safe_bbox(bbox, width, height):
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None

        try:
            x1, y1, x2, y2 = map(int, bbox)
        except (TypeError, ValueError):
            return None

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    # ---------------------------------------------------------
    # BUILD FRAME INDEXES
    # ---------------------------------------------------------

    def build_activity_index(self, activity_report):
        activity_index = defaultdict(dict)

        for animal_id, animal_data in activity_report.get(
            "animals", {}
        ).items():

            for record in animal_data.get(
                "activity_history", []
            ):
                frame_number = record.get("frame")

                if frame_number is None:
                    continue

                activity_index[int(frame_number)][str(animal_id)] = {
                    "activity": record.get(
                        "activity", "unknown"
                    ),
                    "speed": record.get(
                        "speed_body_lengths_per_second"
                    ),
                    "direction": record.get(
                        "direction", "unknown"
                    ),
                    "confidence": record.get(
                        "activity_confidence", 0.0
                    ),
                    "movement_valid": record.get(
                        "movement_valid", True
                    ),
                }

        return activity_index

    def build_proximity_index(self, activity_report):
        proximity_index = defaultdict(dict)

        interaction = activity_report.get(
            "human_wildlife_interaction", {}
        )

        histories = interaction.get("history", {})

        for animal_id, records in histories.items():
            for record in records:
                frame_number = record.get("frame")

                if frame_number is None:
                    continue

                proximity_index[int(frame_number)][
                    str(animal_id)
                ] = {
                    "risk": record.get(
                        "risk_level", "distant"
                    ),
                    "distance": record.get(
                        "relative_distance_body_lengths"
                    ),
                }

        return proximity_index

    def build_event_index(self, activity_report):
        event_index = defaultdict(list)

        events = activity_report.get("events", [])

        for event in events:
            frame_number = event.get("frame")

            if frame_number is None:
                continue

            event_index[int(frame_number)].append(event)

        return event_index

    # ---------------------------------------------------------
    # DRAW ANIMAL DETECTIONS
    # ---------------------------------------------------------

    def draw_animal(
        self,
        frame,
        detection,
        activity_data,
        proximity_data=None,
    ):
        height, width = frame.shape[:2]

        bbox = self.safe_bbox(
            detection.get("bbox"),
            width,
            height,
        )

        if bbox is None:
            return

        x1, y1, x2, y2 = bbox

        animal_id = str(
            detection.get("animal_id")
            or detection.get("tracker_id")
            or "UNKNOWN"
        )

        species = str(
            detection.get("species")
            or detection.get("class_name")
            or detection.get("label")
            or "unknown"
        ).upper()

        detection_confidence = detection.get("confidence")

        activity = activity_data.get(
            "activity", "unknown"
        )

        color = self.activity_colors.get(
            activity,
            self.activity_colors["unknown"],
        )

        # Bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        # Animal ID and species
        identity_label = f"{animal_id} | {species}"

        self.draw_text(
            frame,
            identity_label,
            (x1, max(22, y1 - 8)),
            color=(255, 255, 255),
            background=color,
            scale=0.52,
            thickness=2,
        )

        # Activity
        activity_label = activity.upper()

        self.draw_text(
            frame,
            activity_label,
            (x1, y2 + 22),
            color=(255, 255, 255),
            background=color,
        )

        # Speed
        speed = activity_data.get("speed")

        if self.show_speed and speed is not None:
            self.draw_text(
                frame,
                f"Speed: {speed:.2f} BL/s",
                (x1, y2 + 45),
                background=(35, 35, 35),
            )

        # Activity confidence
        confidence = activity_data.get("confidence")

        if self.show_confidence and confidence is not None:
            self.draw_text(
                frame,
                f"Activity confidence: {confidence:.2f}",
                (x1, y2 + 68),
                background=(35, 35, 35),
            )

        # Detection confidence
        if detection_confidence is not None:
            try:
                self.draw_text(
                    frame,
                    f"Detection: {float(detection_confidence):.2f}",
                    (x1, y2 + 91),
                    background=(35, 35, 35),
                )
            except (TypeError, ValueError):
                pass

        # Direction
        direction = activity_data.get("direction")

        if direction and direction != "unknown":
            self.draw_text(
                frame,
                f"Direction: {direction}",
                (x1, y2 + 114),
                background=(35, 35, 35),
            )

        # Human-wildlife proximity
        if self.show_human_proximity and proximity_data:
            risk = proximity_data.get("risk", "distant")

            if risk != "distant":
                risk_color = self.risk_colors.get(
                    risk,
                    (255, 255, 255),
                )

                distance = proximity_data.get("distance")

                label = f"HUMAN PROXIMITY: {risk.upper()}"

                if distance is not None:
                    label += f" ({distance:.2f} BL)"

                self.draw_text(
                    frame,
                    label,
                    (x1, y2 + 137),
                    color=(255, 255, 255),
                    background=risk_color,
                    scale=0.48,
                    thickness=2,
                )

    # ---------------------------------------------------------
    # DRAW EVENT ALERTS
    # ---------------------------------------------------------

    def draw_events(self, frame, events):
        if not self.show_anomalies or not events:
            return

        height, width = frame.shape[:2]

        y = 35

        for event in events[:4]:
            event_type = event.get(
                "event_type", "behavior_event"
            )

            confidence = event.get("confidence", 0.0)

            label = (
                f"ALERT: {event_type.replace('_', ' ').upper()}"
                f" | {confidence:.2f}"
            )

            self.draw_text(
                frame,
                label,
                (max(10, width - 430), y),
                color=(255, 255, 255),
                background=(0, 0, 180),
                scale=0.45,
                thickness=2,
            )

            y += 30

    # ---------------------------------------------------------
    # VIDEO HUD
    # ---------------------------------------------------------

    def draw_hud(
        self,
        frame,
        frame_number,
        total_frames,
        fps,
        timestamp,
        summary,
    ):
        height, width = frame.shape[:2]

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (width, 85),
            (15, 20, 30),
            -1,
        )

        cv2.addWeighted(
            overlay,
            0.75,
            frame,
            0.25,
            0,
            frame,
        )

        self.draw_text(
            frame,
            "WILDLIFE INTELLIGENCE | BEHAVIOR ANALYSIS",
            (15, 27),
            scale=0.68,
            thickness=2,
        )

        self.draw_text(
            frame,
            f"Frame: {frame_number}/{total_frames}",
            (15, 55),
        )

        self.draw_text(
            frame,
            f"Time: {timestamp:.2f}s",
            (240, 55),
        )

        self.draw_text(
            frame,
            f"FPS: {fps:.2f}",
            (400, 55),
        )

        self.draw_text(
            frame,
            f"Animals: {summary.get('total_animals', 0)}",
            (510, 55),
        )

        self.draw_text(
            frame,
            f"Walking: {summary.get('walking_animals', 0)}",
            (650, 55),
        )

        self.draw_text(
            frame,
            f"Running: {summary.get('running_animals', 0)}",
            (800, 55),
        )

        self.draw_text(
            frame,
            f"Stationary: {summary.get('stationary_animals', 0)}",
            (950, 55),
        )

        self.draw_text(
            frame,
            "AI WILDLIFE MONITORING",
            (max(10, width - 260), height - 18),
            scale=0.45,
            background=(20, 20, 20),
        )

    # ---------------------------------------------------------
    # MAIN VIDEO GENERATION
    # ---------------------------------------------------------

    def generate_video(
        self,
        video_path,
        tracking_result,
        activity_report,
        output_path=None,
    ):
        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        if output_path is None:
            output_path = (
                self.output_dir
                / f"{video_path.stem}_behavior_annotated.mp4"
            )
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        frame_detections = tracking_result.get(
            "frame_detections", []
        )

        if not isinstance(frame_detections, list):
            raise ValueError(
                "Tracking result has no valid frame_detections list."
            )

        detections_by_frame = {}

        for frame_data in frame_detections:
            if not isinstance(frame_data, dict):
                continue

            frame_number = frame_data.get("frame")

            if frame_number is None:
                continue

            detections_by_frame[int(frame_number)] = (
                frame_data.get("detections", [])
            )

        activity_index = self.build_activity_index(
            activity_report
        )

        proximity_index = self.build_proximity_index(
            activity_report
        )

        event_index = self.build_event_index(
            activity_report
        )

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                f"Unable to open video: {video_path}"
            )

        fps = capture.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25.0

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():
            capture.release()
            raise RuntimeError(
                f"Unable to create output video: {output_path}"
            )

        summary = activity_report.get("summary", {})

        frame_number = 0

        print("\nGenerating behavior-annotated video...")

        try:
            while True:
                success, frame = capture.read()

                if not success:
                    break

                current_detections = detections_by_frame.get(
                    frame_number, []
                )

                current_activities = activity_index.get(
                    frame_number, {}
                )

                current_proximity = proximity_index.get(
                    frame_number, {}
                )

                for detection in current_detections:
                    if not isinstance(detection, dict):
                        continue

                    animal_id = str(
                        detection.get("animal_id")
                        or detection.get("tracker_id")
                        or "UNKNOWN"
                    )

                    activity_data = current_activities.get(
                        animal_id,
                        {
                            "activity": "unknown",
                            "speed": None,
                            "direction": "unknown",
                            "confidence": 0.0,
                        },
                    )

                    proximity_data = current_proximity.get(
                        animal_id
                    )

                    self.draw_animal(
                        frame,
                        detection,
                        activity_data,
                        proximity_data,
                    )

                timestamp = frame_number / fps

                self.draw_events(
                    frame,
                    event_index.get(frame_number, []),
                )

                self.draw_hud(
                    frame,
                    frame_number + 1,
                    total_frames,
                    fps,
                    timestamp,
                    summary,
                )

                writer.write(frame)

                frame_number += 1

                if frame_number % 100 == 0:
                    print(
                        f"Processed {frame_number}/{total_frames} frames"
                    )

        finally:
            capture.release()
            writer.release()

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("Output video was not generated.")

        print("\n======================================")
        print("BEHAVIOR VIDEO GENERATION COMPLETED")
        print("======================================")
        print(f"Input video:  {video_path.resolve()}")
        print(f"Output video: {output_path.resolve()}")
        print(f"Frames:       {frame_number}")
        print(f"File size:    {output_path.stat().st_size / (1024 * 1024):.2f} MB")

        return str(output_path.resolve())

    # ---------------------------------------------------------
    # COMPLETE PIPELINE
    # ---------------------------------------------------------

    def run_pipeline(
        self,
        video_path,
        tracking_json_path,
        output_path=None,
    ):
        print("\nLoading tracking results...")

        tracking_result = self.load_json(
            tracking_json_path
        )

        print("Running Phase 4.1-4.5 activity recognition...")

        activity_agent = WildlifeActivityRecognitionAgent(
            output_dir=str(self.output_dir)
        )

        activity_report = activity_agent.process_tracking_result(
            tracking_result=tracking_result,
            fps=None,
            video_name=Path(video_path).name,
            save=True,
        )

        print("\nActivity analysis completed.")

        print(
            json.dumps(
                activity_report.get("summary", {}),
                indent=4,
            )
        )

        print("\nGenerating annotated MP4...")

        video_output = self.generate_video(
            video_path=video_path,
            tracking_result=tracking_result,
            activity_report=activity_report,
            output_path=output_path,
        )

        return {
            "video_output": video_output,
            "report_path": activity_report.get("report_path"),
            "summary": activity_report.get("summary", {}),
        }


# -------------------------------------------------------------
# COMMAND LINE
# -------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Wildlife behavior video generation pipeline"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Original wildlife video path",
    )

    parser.add_argument(
        "--tracking",
        required=True,
        help="Tracking JSON path",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output MP4 path",
    )

    args = parser.parse_args()

    renderer = WildlifeBehaviorVideoRenderer()

    result = renderer.run_pipeline(
        video_path=args.video,
        tracking_json_path=args.tracking,
        output_path=args.output,
    )

    print("\nFINAL OUTPUT")
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
