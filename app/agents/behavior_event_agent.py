import torch
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import (
    YOLO_MODEL_PATH,
    YOLO_CONFIDENCE,
    DEVICE,
)


class WildlifeBehaviorEventAgent:

    def __init__(
        self,
        sample_interval=1,
        stationary_threshold=0.15,
        walking_threshold=1.5,
        running_threshold=3.0,
        direction_change_threshold=100.0,
        acceleration_threshold=1.5,
        disappearance_seconds=2.0,
        event_cooldown=3.0,
    ):

        self.sample_interval = max(1, sample_interval)

        self.stationary_threshold = stationary_threshold
        self.walking_threshold = walking_threshold
        self.running_threshold = running_threshold

        self.direction_change_threshold = direction_change_threshold
        self.acceleration_threshold = acceleration_threshold

        self.disappearance_seconds = disappearance_seconds
        self.event_cooldown = event_cooldown

        self.base_dir = Path(__file__).resolve().parents[2]

        self.output_dir = (
            self.base_dir
            / "data"
            / "outputs"
            / "behavior"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.prefixes = {
            "elephant": "ELE",
            "buffalo": "BUF",
            "rhino": "RHI",
            "zebra": "ZEB",
        }

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            and str(DEVICE).lower() != "cpu"
            else "cpu"
        )

        self.detector = YOLO(str(YOLO_MODEL_PATH))

        if self.detector.task != "detect":
            raise ValueError(
                "Behavior detection requires a YOLO detection model."
            )

    def _class_name(self, class_id):

        names = self.detector.names

        if isinstance(names, dict):
            return str(
                names.get(class_id, class_id)
            ).lower()

        return str(names[class_id]).lower()

    @staticmethod
    def _calculate_speed(previous, current):

        x1, y1, previous_time, previous_height = previous
        x2, y2, current_time, current_height = current

        elapsed = current_time - previous_time

        if elapsed <= 0:
            return 0.0

        distance = np.linalg.norm(
            np.array([x2 - x1, y2 - y1])
        )

        average_height = max(
            (previous_height + current_height) / 2,
            1.0,
        )

        # Speed is measured in approximate body lengths per second.
        return float(
            distance / average_height / elapsed
        )

    @staticmethod
    def _calculate_direction_change(
        point_a,
        point_b,
        point_c,
    ):

        vector_1 = np.array([
            point_b[0] - point_a[0],
            point_b[1] - point_a[1],
        ])

        vector_2 = np.array([
            point_c[0] - point_b[0],
            point_c[1] - point_b[1],
        ])

        norm_1 = np.linalg.norm(vector_1)
        norm_2 = np.linalg.norm(vector_2)

        if norm_1 == 0 or norm_2 == 0:
            return 0.0

        cosine = np.dot(
            vector_1,
            vector_2,
        ) / (norm_1 * norm_2)

        cosine = np.clip(cosine, -1.0, 1.0)

        return float(
            np.degrees(np.arccos(cosine))
        )

    def _classify_behavior(self, speed):

        if speed <= self.stationary_threshold:
            return "stationary"

        if speed <= self.walking_threshold:
            return "walking"

        if speed <= self.running_threshold:
            return "rapid_movement"

        return "running"

    def _add_event(
        self,
        events,
        event_cooldowns,
        animal_id,
        species,
        event_type,
        timestamp,
        frame_number,
        details=None,
    ):

        cooldown_key = (
            animal_id,
            event_type,
        )

        last_event_time = event_cooldowns.get(
            cooldown_key,
            -float("inf"),
        )

        if (
            timestamp - last_event_time
            < self.event_cooldown
        ):
            return

        event_cooldowns[cooldown_key] = timestamp

        events.append({
            "animal_id": animal_id,
            "species": species,
            "event_type": event_type,
            "timestamp_seconds": round(timestamp, 2),
            "frame_number": frame_number,
            "details": details or {},
        })

    def process_video(self, video_path):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError(
                f"Cannot open video: {video_path}"
            )

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        capture.release()

        video_stem = video_path.stem

        output_video = (
            self.output_dir
            / f"{video_stem}_behavior.mp4"
        )

        output_json = (
            self.output_dir
            / f"{video_stem}_events.json"
        )

        writer = None

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_video),
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():
            raise RuntimeError(
                f"Cannot create output video: {output_video}"
            )

        tracks = {}
        events = []
        event_cooldowns = {}

        frame_index = 0

        results = self.detector.track(
            source=str(video_path),
            tracker="bytetrack.yaml",
            persist=True,
            conf=YOLO_CONFIDENCE,
            device=self.device,
            stream=True,
            verbose=False,
            save=False,
        )

        try:

            for result in results:

                frame_index += 1

                timestamp = (
                    frame_index - 1
                ) / fps

                annotated_frame = result.plot()

                if (
                    frame_index % self.sample_interval == 0
                ):

                    boxes = result.boxes

                    if (
                        boxes is not None
                        and boxes.id is not None
                    ):

                        xyxy = boxes.xyxy.cpu().numpy()

                        class_ids = (
                            boxes.cls.int().cpu().numpy()
                        )

                        tracker_ids = (
                            boxes.id.int().cpu().numpy()
                        )

                        confidences = (
                            boxes.conf.cpu().numpy()
                        )

                        frame_height, frame_width = (
                            result.orig_img.shape[:2]
                        )

                        observed_ids = set()

                        for (
                            bbox,
                            class_id,
                            tracker_id,
                            confidence,
                        ) in zip(
                            xyxy,
                            class_ids,
                            tracker_ids,
                            confidences,
                        ):

                            species = self._class_name(
                                int(class_id)
                            )

                            if species not in self.prefixes:
                                continue

                            if float(confidence) < YOLO_CONFIDENCE:
                                continue

                            x1, y1, x2, y2 = map(
                                int,
                                bbox,
                            )

                            x1 = max(
                                0,
                                min(x1, frame_width - 1),
                            )

                            y1 = max(
                                0,
                                min(y1, frame_height - 1),
                            )

                            x2 = max(
                                0,
                                min(x2, frame_width),
                            )

                            y2 = max(
                                0,
                                min(y2, frame_height),
                            )

                            if x2 <= x1 or y2 <= y1:
                                continue

                            center_x = (x1 + x2) / 2
                            center_y = (y1 + y2) / 2

                            bbox_height = max(
                                y2 - y1,
                                1,
                            )

                            tracker_id = int(tracker_id)

                            track_key = (
                                species,
                                tracker_id,
                            )

                            observed_ids.add(track_key)

                            if track_key not in tracks:

                                animal_id = (
                                    f"{self.prefixes[species]}"
                                    f"-TRACK-{tracker_id:06d}"
                                )

                                tracks[track_key] = {
                                    "animal_id": animal_id,
                                    "species": species,
                                    "tracker_id": tracker_id,
                                    "first_seen": timestamp,
                                    "last_seen": timestamp,
                                    "last_frame": frame_index,
                                    "positions": [],
                                    "behavior": "unknown",
                                    "observations": 0,
                                    "behavior_history": [],
                                    "max_confidence": 0.0,
                                }

                                self._add_event(
                                    events,
                                    event_cooldowns,
                                    animal_id,
                                    species,
                                    "animal_appeared",
                                    timestamp,
                                    frame_index,
                                )

                            track = tracks[track_key]

                            track["last_seen"] = timestamp
                            track["last_frame"] = frame_index

                            track["observations"] += 1

                            track["max_confidence"] = max(
                                track["max_confidence"],
                                float(confidence),
                            )

                            position = (
                                center_x,
                                center_y,
                                timestamp,
                                bbox_height,
                            )

                            track["positions"].append(
                                position
                            )

                            # Keep only recent movement history.
                            track["positions"] = [
                                p for p in track["positions"]
                                if timestamp - p[2] <= 5.0
                            ]

                            positions = track["positions"]

                            if len(positions) < 2:
                                continue

                            previous = positions[-2]
                            current = positions[-1]

                            speed = self._calculate_speed(
                                previous,
                                current,
                            )

                            new_behavior = (
                                self._classify_behavior(speed)
                            )

                            old_behavior = track["behavior"]

                            if new_behavior != old_behavior:

                                track["behavior"] = new_behavior

                                track["behavior_history"].append({
                                    "behavior": new_behavior,
                                    "timestamp_seconds": round(
                                        timestamp,
                                        2,
                                    ),
                                    "speed_body_lengths_per_second": round(
                                        speed,
                                        3,
                                    ),
                                })

                                self._add_event(
                                    events,
                                    event_cooldowns,
                                    track["animal_id"],
                                    species,
                                    "behavior_changed",
                                    timestamp,
                                    frame_index,
                                    {
                                        "previous_behavior": old_behavior,
                                        "new_behavior": new_behavior,
                                        "speed_body_lengths_per_second": round(
                                            speed,
                                            3,
                                        ),
                                    },
                                )

                            if new_behavior == "running":

                                self._add_event(
                                    events,
                                    event_cooldowns,
                                    track["animal_id"],
                                    species,
                                    "running_detected",
                                    timestamp,
                                    frame_index,
                                    {
                                        "speed_body_lengths_per_second": round(
                                            speed,
                                            3,
                                        ),
                                    },
                                )

                            elif new_behavior == "rapid_movement":

                                self._add_event(
                                    events,
                                    event_cooldowns,
                                    track["animal_id"],
                                    species,
                                    "rapid_movement_detected",
                                    timestamp,
                                    frame_index,
                                    {
                                        "speed_body_lengths_per_second": round(
                                            speed,
                                            3,
                                        ),
                                    },
                                )

                            if len(positions) >= 3:

                                direction_change = (
                                    self._calculate_direction_change(
                                        positions[-3],
                                        positions[-2],
                                        positions[-1],
                                    )
                                )

                                if (
                                    direction_change
                                    >= self.direction_change_threshold
                                    and speed
                                    > self.stationary_threshold
                                ):

                                    self._add_event(
                                        events,
                                        event_cooldowns,
                                        track["animal_id"],
                                        species,
                                        "sudden_direction_change",
                                        timestamp,
                                        frame_index,
                                        {
                                            "angle_degrees": round(
                                                direction_change,
                                                2,
                                            ),
                                        },
                                    )

                                previous_speed = (
                                    self._calculate_speed(
                                        positions[-3],
                                        positions[-2],
                                    )
                                )

                                elapsed = (
                                    positions[-1][2]
                                    - positions[-2][2]
                                )

                                acceleration = (
                                    (speed - previous_speed)
                                    / elapsed
                                    if elapsed > 0
                                    else 0.0
                                )

                                if (
                                    acceleration
                                    >= self.acceleration_threshold
                                ):

                                    self._add_event(
                                        events,
                                        event_cooldowns,
                                        track["animal_id"],
                                        species,
                                        "sudden_acceleration",
                                        timestamp,
                                        frame_index,
                                        {
                                            "acceleration": round(
                                                acceleration,
                                                3,
                                            ),
                                            "current_speed": round(
                                                speed,
                                                3,
                                            ),
                                        },
                                    )

                            # Draw current behavior label.
                            label = (
                                f"{track['animal_id']} | "
                                f"{track['behavior']}"
                            )

                            cv2.putText(
                                annotated_frame,
                                label,
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 255),
                                2,
                            )

                    # Detect tracks that have disappeared.
                    for track_key, track in tracks.items():

                        if track_key in observed_ids:
                            continue

                        if track.get("disappearance_reported"):
                            continue

                        missing_duration = (
                            timestamp - track["last_seen"]
                        )

                        if (
                            missing_duration
                            >= self.disappearance_seconds
                        ):

                            track["disappearance_reported"] = True

                            self._add_event(
                                events,
                                event_cooldowns,
                                track["animal_id"],
                                track["species"],
                                "animal_disappeared",
                                track["last_seen"],
                                track["last_frame"],
                                {
                                    "missing_duration_seconds": round(
                                        missing_duration,
                                        2,
                                    ),
                                },
                            )

                writer.write(annotated_frame)

        finally:
            writer.release()

        # Close tracks still present at the end of the video.
        for track_key, track in tracks.items():

            if track.get("disappearance_reported"):
                continue

            self._add_event(
                events,
                event_cooldowns,
                track["animal_id"],
                track["species"],
                "video_ended_while_visible",
                track["last_seen"],
                track["last_frame"],
            )

        behavior_counts = defaultdict(int)

        species_counts = defaultdict(int)

        for track in tracks.values():

            species_counts[track["species"]] += 1

            behavior_counts[
                track["behavior"]
            ] += 1

        event_counts = defaultdict(int)

        for event in events:
            event_counts[event["event_type"]] += 1

        report = {
            "status": "success",
            "video": video_path.name,
            "agent": "WildlifeBehaviorEventAgent",
            "detection_model": Path(
                YOLO_MODEL_PATH
            ).name,
            "tracking_algorithm": "ByteTrack",
            "device": self.device,

            "video_info": {
                "fps": round(fps, 2),
                "total_frames": frame_count,
                "duration_seconds": round(
                    frame_count / fps,
                    2,
                ) if frame_count else 0,
                "resolution": {
                    "width": width,
                    "height": height,
                },
            },

            "summary": {
                "unique_tracks": len(tracks),
                "total_events": len(events),
                "species_counts": dict(species_counts),
                "final_behavior_counts": dict(
                    behavior_counts
                ),
                "event_counts": dict(event_counts),
            },

            "tracks": list(tracks.values()),
            "events": events,

            "outputs": {
                "annotated_video": str(output_video),
                "event_report": str(output_json),
            },

            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        with open(
            output_json,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                default=lambda value: (
                    value.item()
                    if isinstance(value, np.generic)
                    else value
                ),
            )

        return report
