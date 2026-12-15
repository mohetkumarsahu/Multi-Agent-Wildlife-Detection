
import json
import math
import statistics

from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path


class WildlifeActivityRecognitionAgent:
    """
    Phase 4.1-4.5:
        4.1 Activity recognition
        4.2 Movement analytics
        4.3 Anomaly detection
        4.4 Human-wildlife proximity analysis
        4.5 Behavior history and reporting

    Movement is estimated in image-space body lengths.
    It is not calibrated real-world distance or velocity.
    """

    def __init__(
        self,
        stationary_threshold=0.15,
        running_threshold=1.5,
        smoothing_window=5,
        minimum_observations=5,
        minimum_track_duration=0.5,
        minimum_transition_samples=3,
        minimum_transition_duration=0.75,
        inactivity_duration=8.0,
        sudden_direction_change=120.0,
        acceleration_threshold=3.0,
        erratic_direction_changes=5,
        event_cooldown=3.0,
        max_speed_outlier=8.0,
        max_gap_seconds=2.0,
        human_proximity_high=1.5,
        human_proximity_medium=3.0,
        human_proximity_low=5.0,
        human_time_tolerance=1.0,
        output_dir="data/outputs/behavior",
    ):
        self.stationary_threshold = float(stationary_threshold)
        self.running_threshold = float(running_threshold)

        self.smoothing_window = max(3, int(smoothing_window))
        self.minimum_observations = max(2, int(minimum_observations))
        self.minimum_track_duration = max(
            0.0, float(minimum_track_duration)
        )

        self.minimum_transition_samples = max(
            2, int(minimum_transition_samples)
        )
        self.minimum_transition_duration = max(
            0.0, float(minimum_transition_duration)
        )

        self.inactivity_duration = max(
            1.0, float(inactivity_duration)
        )

        self.sudden_direction_change = float(
            sudden_direction_change
        )
        self.acceleration_threshold = float(
            acceleration_threshold
        )
        self.erratic_direction_changes = max(
            3, int(erratic_direction_changes)
        )

        self.event_cooldown = max(0.0, float(event_cooldown))
        self.max_speed_outlier = float(max_speed_outlier)
        self.max_gap_seconds = float(max_gap_seconds)

        self.human_proximity_high = float(human_proximity_high)
        self.human_proximity_medium = float(human_proximity_medium)
        self.human_proximity_low = float(human_proximity_low)
        self.human_time_tolerance = float(human_time_tolerance)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("Wildlife Activity Recognition Agent initialized.")

    # =========================================================
    # GENERAL UTILITIES
    # =========================================================

    @staticmethod
    def _safe_float(value, default=None):
        try:
            result = float(value)

            if not math.isfinite(result):
                return default

            return result

        except (TypeError, ValueError):
            return default

    @staticmethod
    def _normalize_species(value):
        if value is None:
            return "unknown"

        return str(value).strip().lower()

    @staticmethod
    def _get_bbox(detection):
        bbox = detection.get("bbox")

        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None

        try:
            x1, y1, x2, y2 = map(float, bbox)
        except (TypeError, ValueError):
            return None

        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    @staticmethod
    def _center(bbox):
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @staticmethod
    def _bbox_height(bbox):
        return max(1.0, bbox[3] - bbox[1])

    @staticmethod
    def _median(values):
        return float(statistics.median(values)) if values else 0.0

    @staticmethod
    def _clamp(value, lower=0.0, upper=1.0):
        return max(lower, min(upper, float(value)))

    @staticmethod
    def _angle_difference(angle_a, angle_b):
        difference = abs(angle_a - angle_b) % 360.0
        return min(difference, 360.0 - difference)

    @staticmethod
    def _calculate_angle(dx, dy):
        return (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0

    @staticmethod
    def _direction_name(angle):
        directions = [
            "east",
            "south-east",
            "south",
            "south-west",
            "west",
            "north-west",
            "north",
            "north-east",
        ]

        index = int(((angle + 22.5) % 360.0) / 45.0)
        return directions[index]

    @staticmethod
    def _is_human_detection(detection):
        labels = [
            detection.get("species"),
            detection.get("class_name"),
            detection.get("class"),
            detection.get("label"),
            detection.get("name"),
        ]

        human_labels = {
            "person",
            "people",
            "human",
            "humans",
            "pedestrian",
        }

        return any(
            str(label).strip().lower() in human_labels
            for label in labels
            if label is not None
        )

    def _classify_speed(self, speed):
        if speed is None:
            return "unknown"

        if speed <= self.stationary_threshold:
            return "stationary"

        if speed >= self.running_threshold:
            return "running"

        return "walking"

    # =========================================================
    # INPUT EXTRACTION
    # =========================================================

    def _extract_observations(self, tracking_result, fps=None):
        if not isinstance(tracking_result, dict):
            raise ValueError("tracking_result must be a dictionary.")

        frame_detections = tracking_result.get("frame_detections")

        if not isinstance(frame_detections, list):
            raise ValueError(
                "tracking_result must contain a frame_detections list."
            )

        fps = self._safe_float(fps, 0.0)

        if fps <= 0:
            video_info = tracking_result.get("video_info", {})
            fps = self._safe_float(video_info.get("fps"), 0.0)

        if fps <= 0:
            fps = 1.0

        animals = defaultdict(list)
        humans = []

        for frame_data in frame_detections:
            if not isinstance(frame_data, dict):
                continue

            frame_number = self._safe_float(
                frame_data.get("frame"), 0
            )

            timestamp = self._safe_float(
                frame_data.get("timestamp_seconds")
            )

            if timestamp is None:
                timestamp = frame_number / fps

            detections = frame_data.get("detections", [])

            if not isinstance(detections, list):
                continue

            for detection in detections:
                if not isinstance(detection, dict):
                    continue

                bbox = self._get_bbox(detection)

                if bbox is None:
                    continue

                center = self._center(bbox)

                if self._is_human_detection(detection):
                    human_id = (
                        detection.get("human_id")
                        or detection.get("tracker_id")
                        or detection.get("animal_id")
                    )

                    humans.append({
                        "timestamp": float(timestamp),
                        "frame": int(frame_number),
                        "bbox": bbox,
                        "center": center,
                        "track_id": (
                            str(human_id)
                            if human_id is not None
                            else None
                        ),
                    })
                    continue

                animal_id = (
                    detection.get("animal_id")
                    or detection.get("tracker_id")
                )

                if animal_id is None:
                    continue

                species = self._normalize_species(
                    detection.get("species")
                    or detection.get("class_name")
                    or detection.get("class")
                    or detection.get("label")
                )

                confidence = self._safe_float(
                    detection.get("confidence")
                )

                animals[str(animal_id)].append({
                    "timestamp": float(timestamp),
                    "frame": int(frame_number),
                    "animal_id": str(animal_id),
                    "species": species,
                    "bbox": bbox,
                    "center": center,
                    "bbox_height": self._bbox_height(bbox),
                    "confidence": confidence,
                })

        for animal_id in animals:
            animals[animal_id].sort(
                key=lambda item: (
                    item["timestamp"],
                    item["frame"],
                )
            )

        humans.sort(key=lambda item: item["timestamp"])

        return animals, humans, fps

    # =========================================================
    # TRACK QUALITY AND NOISE FILTERING
    # =========================================================

    def _validate_track(self, observations):
        if not observations:
            return {
                "valid": False,
                "reason": "no_observations",
                "quality_score": 0.0,
            }

        duration = (
            observations[-1]["timestamp"]
            - observations[0]["timestamp"]
        )

        count = len(observations)

        if count < self.minimum_observations:
            return {
                "valid": False,
                "reason": "insufficient_observations",
                "quality_score": 0.0,
            }

        if duration < self.minimum_track_duration:
            return {
                "valid": False,
                "reason": "track_too_short",
                "quality_score": 0.0,
            }

        confidences = [
            item["confidence"]
            for item in observations
            if item["confidence"] is not None
        ]

        confidence_score = (
            statistics.mean(confidences)
            if confidences
            else 0.5
        )

        duration_score = self._clamp(
            duration / max(1.0, self.minimum_track_duration * 4)
        )

        observation_score = self._clamp(
            count / max(10.0, self.minimum_observations * 3)
        )

        quality = (
            0.40 * duration_score
            + 0.35 * observation_score
            + 0.25 * confidence_score
        )

        return {
            "valid": True,
            "reason": None,
            "quality_score": round(quality, 4),
            "duration_seconds": round(duration, 3),
            "observation_count": count,
        }

    def _filter_position_outliers(self, observations):
        """
        Reject isolated large jumps using a robust local
        displacement estimate.

        The original observation sequence is retained. A separate
        movement_valid flag determines whether an observation
        contributes to movement calculations.
        """

        if len(observations) < 4:
            for item in observations:
                item["movement_valid"] = True
            return observations

        raw_speeds = []

        for index in range(1, len(observations)):
            previous = observations[index - 1]
            current = observations[index]

            dt = current["timestamp"] - previous["timestamp"]

            if dt <= 0 or dt > self.max_gap_seconds:
                raw_speeds.append(None)
                continue

            px, py = previous["center"]
            cx, cy = current["center"]

            distance = math.hypot(cx - px, cy - py)

            reference_height = (
                previous["bbox_height"] + current["bbox_height"]
            ) / 2.0

            speed = distance / max(1.0, reference_height) / dt
            raw_speeds.append(speed)

        valid_speeds = [
            speed for speed in raw_speeds
            if speed is not None
        ]

        median_speed = self._median(valid_speeds)

        deviations = [
            abs(speed - median_speed)
            for speed in valid_speeds
        ]

        mad = self._median(deviations)

        robust_limit = max(
            self.max_speed_outlier,
            median_speed + 6.0 * max(mad, 0.05),
        )

        for item in observations:
            item["movement_valid"] = True

        for index, speed in enumerate(raw_speeds):
            if speed is None:
                observations[index + 1]["movement_valid"] = False
                continue

            if speed > robust_limit:
                observations[index + 1]["movement_valid"] = False

        return observations

    # =========================================================
    # MOVEMENT ANALYTICS
    # =========================================================

    def _calculate_movement(self, observations):
        observations = self._filter_position_outliers(observations)

        raw_speed_history = deque(maxlen=self.smoothing_window)

        previous_valid = None

        for observation in observations:
            movement = {
                "speed": None,
                "smoothed_speed": None,
                "direction_angle": None,
                "direction": "unknown",
                "distance": 0.0,
                "acceleration": None,
                "activity_candidate": "unknown",
                "activity": "unknown",
                "movement_valid": observation["movement_valid"],
            }

            if not observation["movement_valid"]:
                observation["movement"] = movement
                continue

            if previous_valid is not None:
                dt = (
                    observation["timestamp"]
                    - previous_valid["timestamp"]
                )

                if dt <= 0 or dt > self.max_gap_seconds:
                    previous_valid = observation
                    observation["movement"] = movement
                    continue

                px, py = previous_valid["center"]
                cx, cy = observation["center"]

                dx = cx - px
                dy = cy - py

                pixel_distance = math.hypot(dx, dy)

                reference_height = (
                    previous_valid["bbox_height"]
                    + observation["bbox_height"]
                ) / 2.0

                normalized_distance = (
                    pixel_distance / max(1.0, reference_height)
                )

                speed = normalized_distance / dt

                angle = (
                    self._calculate_angle(dx, dy)
                    if pixel_distance > 0
                    else None
                )

                raw_speed_history.append(speed)

                smoothed_speed = self._median(
                    list(raw_speed_history)
                )

                movement.update({
                    "speed": speed,
                    "smoothed_speed": smoothed_speed,
                    "direction_angle": angle,
                    "direction": (
                        self._direction_name(angle)
                        if angle is not None
                        else "stationary"
                    ),
                    "distance": normalized_distance,
                    "activity_candidate": self._classify_speed(
                        smoothed_speed
                    ),
                })

            observation["movement"] = movement
            previous_valid = observation

        return observations

    # =========================================================
    # ACTIVITY CLASSIFICATION AND HYSTERESIS
    # =========================================================

    def _stabilize_activity(self, observations, track_valid):
        stable_activity = "unknown"

        candidate_activity = None
        candidate_start = None
        candidate_count = 0

        for observation in observations:
            movement = observation["movement"]

            if not track_valid or not movement["movement_valid"]:
                movement["activity"] = stable_activity
                movement["activity_confidence"] = 0.0
                continue

            candidate = movement["activity_candidate"]
            timestamp = observation["timestamp"]

            if candidate == "unknown":
                movement["activity"] = stable_activity
                movement["activity_confidence"] = 0.0
                continue

            if stable_activity == "unknown":
                candidate_activity = candidate
                candidate_start = timestamp
                candidate_count += 1

                if candidate_count >= self.minimum_transition_samples:
                    stable_activity = candidate
                    candidate_activity = None
                    candidate_start = None
                    candidate_count = 0

                movement["activity"] = stable_activity
                movement["activity_confidence"] = (
                    0.45 if stable_activity == "unknown" else 0.65
                )
                continue

            if candidate == stable_activity:
                candidate_activity = None
                candidate_start = None
                candidate_count = 0

                movement["activity"] = stable_activity
                movement["activity_confidence"] = 0.8
                continue

            if candidate != candidate_activity:
                candidate_activity = candidate
                candidate_start = timestamp
                candidate_count = 1
            else:
                candidate_count += 1

            duration = max(0.0, timestamp - candidate_start)

            if (
                candidate_count >= self.minimum_transition_samples
                and duration >= self.minimum_transition_duration
            ):
                stable_activity = candidate
                candidate_activity = None
                candidate_start = None
                candidate_count = 0

            movement["activity"] = stable_activity

            evidence_score = self._clamp(
                candidate_count / self.minimum_transition_samples
            )

            movement["activity_confidence"] = round(
                0.55 + 0.35 * evidence_score,
                4,
            )

        return observations

    # =========================================================
    # ACTIVITY EVENTS
    # =========================================================

    def _build_activity_events(self, animal_id, observations):
        events = []

        previous_activity = None
        candidate_activity = None
        candidate_count = 0
        candidate_start = None

        for observation in observations:
            movement = observation["movement"]
            activity = movement["activity"]

            if activity == "unknown":
                continue

            if previous_activity is None:
                previous_activity = activity
                continue

            if activity == previous_activity:
                candidate_activity = None
                candidate_count = 0
                candidate_start = None
                continue

            if activity != candidate_activity:
                candidate_activity = activity
                candidate_start = observation["timestamp"]
                candidate_count = 1
            else:
                candidate_count += 1

            duration = (
                observation["timestamp"] - candidate_start
            )

            if (
                candidate_count >= self.minimum_transition_samples
                and duration >= self.minimum_transition_duration
            ):
                events.append({
                    "animal_id": animal_id,
                    "timestamp_seconds": candidate_start,
                    "frame": observation["frame"],
                    "event_type": "activity_transition",
                    "details": {
                        "previous_activity": previous_activity,
                        "new_activity": activity,
                    },
                    "confidence": round(
                        movement.get("activity_confidence", 0.5),
                        4,
                    ),
                })

                previous_activity = activity
                candidate_activity = None
                candidate_count = 0
                candidate_start = None

        return events

    # =========================================================
    # ANOMALY VALIDATION
    # =========================================================

    def _detect_anomalies(self, animal_id, observations):
        events = []

        direction_changes = deque()
        acceleration_history = deque(maxlen=5)

        previous_direction = None
        previous_speed = None

        inactivity_start = None

        event_last_time = {}
        event_evidence = defaultdict(int)

        def emit(event_type, observation, details, confidence):
            timestamp = observation["timestamp"]

            previous_time = event_last_time.get(event_type)

            if (
                previous_time is not None
                and timestamp - previous_time < self.event_cooldown
            ):
                return

            event_last_time[event_type] = timestamp

            events.append({
                "animal_id": animal_id,
                "timestamp_seconds": timestamp,
                "frame": observation["frame"],
                "event_type": event_type,
                "details": details,
                "confidence": round(
                    self._clamp(confidence), 4
                ),
            })

        for observation in observations:
            movement = observation["movement"]

            if not movement["movement_valid"]:
                continue

            speed = movement["smoothed_speed"]
            angle = movement["direction_angle"]
            timestamp = observation["timestamp"]

            if speed is None:
                continue

            # ---------------------------------------------
            # Direction change
            # ---------------------------------------------

            if angle is not None:
                if previous_direction is not None:
                    angle_change = self._angle_difference(
                        angle,
                        previous_direction["angle"],
                    )

                    if (
                        angle_change >= self.sudden_direction_change
                        and speed > self.stationary_threshold
                        and previous_direction["speed"]
                        > self.stationary_threshold
                    ):
                        direction_changes.append({
                            "timestamp": timestamp,
                            "angle_change": angle_change,
                        })

                        event_evidence[
                            "sudden_direction_change"
                        ] += 1

                        emit(
                            "sudden_direction_change",
                            observation,
                            {
                                "angle_change_degrees": round(
                                    angle_change, 2
                                ),
                                "new_direction": movement["direction"],
                            },
                            min(0.95, 0.5 + angle_change / 360.0),
                        )

                previous_direction = {
                    "angle": angle,
                    "speed": speed,
                }

            # ---------------------------------------------
            # Erratic movement
            # Require several changes within a time window.
            # ---------------------------------------------

            while (
                direction_changes
                and timestamp - direction_changes[0]["timestamp"] > 10.0
            ):
                direction_changes.popleft()

            if (
                len(direction_changes)
                >= self.erratic_direction_changes
            ):
                event_evidence["erratic_movement"] += 1

                emit(
                    "erratic_movement",
                    observation,
                    {
                        "validated_direction_changes": len(
                            direction_changes
                        ),
                        "window_seconds": 10,
                    },
                    min(
                        0.95,
                        0.5 + len(direction_changes) * 0.05,
                    ),
                )

            # ---------------------------------------------
            # Acceleration
            # ---------------------------------------------

            if previous_speed is not None:
                dt = timestamp - previous_speed["timestamp"]

                if dt > 0:
                    acceleration = (
                        speed - previous_speed["speed"]
                    ) / dt

                    movement["acceleration"] = acceleration

                    acceleration_history.append(acceleration)

                    if len(acceleration_history) >= 3:
                        smoothed_acceleration = self._median(
                            list(acceleration_history)
                        )

                        if (
                            abs(smoothed_acceleration)
                            >= self.acceleration_threshold
                        ):
                            event_evidence[
                                "sudden_acceleration_change"
                            ] += 1

                            emit(
                                "sudden_acceleration_change",
                                observation,
                                {
                                    "smoothed_acceleration": round(
                                        smoothed_acceleration, 4
                                    ),
                                    "speed": round(speed, 4),
                                },
                                min(
                                    0.95,
                                    0.5
                                    + abs(smoothed_acceleration)
                                    / max(
                                        1.0,
                                        self.acceleration_threshold * 4,
                                    ),
                                ),
                            )

            # ---------------------------------------------
            # Prolonged inactivity
            # ---------------------------------------------

            if speed <= self.stationary_threshold:
                if inactivity_start is None:
                    inactivity_start = timestamp

                inactive_duration = timestamp - inactivity_start

                if inactive_duration >= self.inactivity_duration:
                    emit(
                        "prolonged_inactivity",
                        observation,
                        {
                            "duration_seconds": round(
                                inactive_duration, 2
                            )
                        },
                        min(
                            0.95,
                            0.6 + inactive_duration / 60.0,
                        ),
                    )
            else:
                inactivity_start = None

            previous_speed = {
                "speed": speed,
                "timestamp": timestamp,
            }

        return events

    # =========================================================
    # HUMAN-WILDLIFE PROXIMITY
    # =========================================================

    def _analyze_human_proximity(
        self,
        animal_observations,
        human_observations,
    ):
        if not human_observations:
            return {
                "available": False,
                "message": (
                    "No human detections were found in "
                    "frame_detections."
                ),
                "distance_unit": "relative_body_lengths",
                "events": [],
                "animal_summary": {},
                "history": {},
            }

        events = []
        history = defaultdict(list)

        for animal_id, observations in animal_observations.items():
            last_risk = None
            last_event_time = None

            for observation in observations:
                animal_x, animal_y = observation["center"]

                nearest_human = None
                nearest_distance = None

                for human in human_observations:
                    dt = abs(
                        human["timestamp"] - observation["timestamp"]
                    )

                    if dt > self.human_time_tolerance:
                        continue

                    human_x, human_y = human["center"]

                    pixel_distance = math.hypot(
                        animal_x - human_x,
                        animal_y - human_y,
                    )

                    relative_distance = (
                        pixel_distance
                        / max(1.0, observation["bbox_height"])
                    )

                    if (
                        nearest_distance is None
                        or relative_distance < nearest_distance
                    ):
                        nearest_distance = relative_distance
                        nearest_human = human

                if nearest_distance is None:
                    continue

                if nearest_distance <= self.human_proximity_high:
                    risk = "high"
                elif nearest_distance <= self.human_proximity_medium:
                    risk = "medium"
                elif nearest_distance <= self.human_proximity_low:
                    risk = "low"
                else:
                    risk = "distant"

                record = {
                    "timestamp_seconds": observation["timestamp"],
                    "frame": observation["frame"],
                    "relative_distance_body_lengths": round(
                        nearest_distance, 4
                    ),
                    "risk_level": risk,
                    "human_track_id": nearest_human["track_id"],
                    "confidence": 0.5,
                }

                history[animal_id].append(record)

                if risk != "distant" and risk != last_risk:
                    timestamp = observation["timestamp"]

                    if (
                        last_event_time is None
                        or timestamp - last_event_time
                        >= self.event_cooldown
                    ):
                        events.append({
                            "animal_id": animal_id,
                            "timestamp_seconds": timestamp,
                            "frame": observation["frame"],
                            "event_type": "human_wildlife_proximity",
                            "details": record,
                            "confidence": 0.5,
                        })

                        last_event_time = timestamp

                last_risk = risk

        summaries = {}

        for animal_id, records in history.items():
            distances = [
                item["relative_distance_body_lengths"]
                for item in records
            ]

            counts = defaultdict(int)

            for item in records:
                counts[item["risk_level"]] += 1

            summaries[animal_id] = {
                "observations": len(records),
                "minimum_relative_distance": round(
                    min(distances), 4
                ),
                "average_relative_distance": round(
                    statistics.mean(distances), 4
                ),
                "risk_observations": dict(counts),
            }

        return {
            "available": True,
            "distance_unit": "relative_body_lengths",
            "message": (
                "Image-space proximity estimate. "
                "Not a real-world distance or verified safety assessment."
            ),
            "events": events,
            "animal_summary": summaries,
            "history": dict(history),
        }

    # =========================================================
    # PER-ANIMAL ANALYSIS
    # =========================================================

    def _analyze_animal(self, animal_id, observations):
        if not observations:
            return None

        track_quality = self._validate_track(observations)

        observations = self._calculate_movement(observations)

        observations = self._stabilize_activity(
            observations,
            track_valid=track_quality["valid"],
        )

        activity_counts = defaultdict(int)
        speeds = []
        directions = []
        activity_history = []

        total_distance = 0.0

        for observation in observations:
            movement = observation["movement"]

            activity = movement["activity"]
            activity_counts[activity] += 1

            if movement["smoothed_speed"] is not None:
                speeds.append(movement["smoothed_speed"])

            if movement["direction"] not in (
                "unknown",
                "stationary",
            ):
                directions.append(movement["direction"])

            total_distance += movement["distance"]

            activity_history.append({
                "timestamp_seconds": observation["timestamp"],
                "frame": observation["frame"],
                "activity": activity,
                "speed_body_lengths_per_second": (
                    round(movement["smoothed_speed"], 4)
                    if movement["smoothed_speed"] is not None
                    else None
                ),
                "direction": movement["direction"],
                "direction_angle": (
                    round(movement["direction_angle"], 2)
                    if movement["direction_angle"] is not None
                    else None
                ),
                "acceleration": (
                    round(movement["acceleration"], 4)
                    if movement["acceleration"] is not None
                    else None
                ),
                "activity_confidence": round(
                    movement["activity_confidence"], 4
                ),
                "movement_valid": movement["movement_valid"],
            })

        valid_activity_counts = {
            key: value
            for key, value in activity_counts.items()
            if key != "unknown"
        }

        dominant_activity = (
            max(
                valid_activity_counts,
                key=valid_activity_counts.get,
            )
            if valid_activity_counts
            else "unknown"
        )

        classified_count = sum(valid_activity_counts.values())
        total_count = len(observations)

        activity_confidence = (
            classified_count / total_count
            if total_count
            else 0.0
        )

        quality_score = track_quality["quality_score"]

        overall_confidence = (
            0.6 * activity_confidence
            + 0.4 * quality_score
        )

        duration = max(
            0.0,
            observations[-1]["timestamp"]
            - observations[0]["timestamp"],
        )

        anomaly_events = (
            self._detect_anomalies(animal_id, observations)
            if track_quality["valid"]
            else []
        )

        activity_events = (
            self._build_activity_events(animal_id, observations)
            if track_quality["valid"]
            else []
        )

        species_counts = defaultdict(int)

        for observation in observations:
            species_counts[observation["species"]] += 1

        species = max(
            species_counts,
            key=species_counts.get,
        )

        valid_observations = sum(
            1 for item in observations
            if item["movement_valid"]
        )

        return {
            "animal_id": animal_id,
            "species": species,
            "observations": total_count,
            "duration_seconds": round(duration, 3),
            "track_quality": track_quality,
            "dominant_activity": dominant_activity,
            "activity_confidence": round(
                activity_confidence, 4
            ),
            "overall_confidence": round(
                overall_confidence, 4
            ),
            "activity_counts": dict(activity_counts),
            "valid_movement_observations": valid_observations,
            "filtered_movement_observations": (
                total_count - valid_observations
            ),
            "average_speed_body_lengths_per_second": (
                round(statistics.mean(speeds), 4)
                if speeds else 0.0
            ),
            "maximum_speed_body_lengths_per_second": (
                round(max(speeds), 4)
                if speeds else 0.0
            ),
            "estimated_distance_body_lengths": round(
                total_distance, 4
            ),
            "movement_direction_counts": {
                direction: directions.count(direction)
                for direction in sorted(set(directions))
            },
            "activity_history": activity_history,
            "activity_events": activity_events,
            "events": anomaly_events,
        }

    # =========================================================
    # MAIN ANALYSIS
    # =========================================================

    def analyze_tracking_result(
        self,
        tracking_result,
        fps=None,
        video_name="unknown_video",
    ):
        animal_observations, human_observations, fps = (
            self._extract_observations(
                tracking_result,
                fps=fps,
            )
        )

        animal_results = {}
        all_events = []

        species_summary = defaultdict(
            lambda: {
                "animals": 0,
                "stationary": 0,
                "walking": 0,
                "running": 0,
                "unknown": 0,
            }
        )

        for animal_id, observations in animal_observations.items():
            result = self._analyze_animal(
                animal_id,
                observations,
            )

            if result is None:
                continue

            animal_results[animal_id] = result

            species = result["species"]
            species_summary[species]["animals"] += 1

            dominant = result["dominant_activity"]

            if dominant in species_summary[species]:
                species_summary[species][dominant] += 1

            all_events.extend(result["events"])
            all_events.extend(result["activity_events"])

        human_analysis = self._analyze_human_proximity(
            animal_observations,
            human_observations,
        )

        all_events.extend(human_analysis["events"])

        all_events.sort(
            key=lambda item: item["timestamp_seconds"]
        )

        activity_totals = defaultdict(int)

        for result in animal_results.values():
            activity_totals[result["dominant_activity"]] += 1

        total_observations = sum(
            len(items)
            for items in animal_observations.values()
        )

        report = {
            "video": video_name,
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "agent": "WildlifeActivityRecognitionAgent",
            "version": "3.0",
            "configuration": {
                "stationary_threshold": self.stationary_threshold,
                "running_threshold": self.running_threshold,
                "minimum_observations": self.minimum_observations,
                "minimum_track_duration": self.minimum_track_duration,
                "minimum_transition_samples": (
                    self.minimum_transition_samples
                ),
                "minimum_transition_duration": (
                    self.minimum_transition_duration
                ),
                "smoothing_window": self.smoothing_window,
                "max_speed_outlier": self.max_speed_outlier,
            },
            "measurement_notes": {
                "speed": (
                    "Approximate body lengths per second from "
                    "bounding-box center displacement."
                ),
                "distance": (
                    "Accumulated image-space displacement normalized "
                    "by bounding-box height."
                ),
                "direction": (
                    "Image-coordinate direction. Camera motion and "
                    "perspective are not compensated."
                ),
                "confidence": (
                    "Heuristic software confidence score, not a "
                    "calibrated probability of biological correctness."
                ),
                "human_proximity": (
                    "Relative image-space proximity, not metres."
                ),
            },
            "summary": {
                "total_animals": len(animal_results),
                "total_observations": total_observations,
                "total_human_observations": len(human_observations),
                "stationary_animals": activity_totals["stationary"],
                "walking_animals": activity_totals["walking"],
                "running_animals": activity_totals["running"],
                "unknown_animals": activity_totals["unknown"],
                "total_activity_events": len(all_events),
                "human_proximity_available": human_analysis[
                    "available"
                ],
            },
            "species_summary": dict(species_summary),
            "animals": animal_results,
            "human_wildlife_interaction": human_analysis,
            "events": all_events,
        }

        return report

    # =========================================================
    # REPORT SAVING
    # =========================================================

    def save_report(self, result, filename=None):
        if filename is None:
            video_name = result.get("video", "unknown_video")
            safe_name = Path(str(video_name)).stem

            filename = f"{safe_name}_activity_report.json"

        output_path = self.output_dir / filename
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(f"Activity report: {output_path.resolve()}")

        return str(output_path.resolve())

    def process_tracking_result(
        self,
        tracking_result,
        fps=None,
        video_name="unknown_video",
        save=True,
        filename=None,
    ):
        result = self.analyze_tracking_result(
            tracking_result=tracking_result,
            fps=fps,
            video_name=video_name,
        )

        if save:
            result["report_path"] = self.save_report(
                result,
                filename=filename,
            )

        return result
