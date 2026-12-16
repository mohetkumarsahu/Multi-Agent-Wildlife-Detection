
from collections import defaultdict
from pathlib import Path
import json
import math

import cv2
import numpy as np

from app.config import DEVICE

from app.agents.multi_model_detection_agent import (
    MultiModelDetectionAgent
)

from app.agents.reid_agent import (
    DINOv2ReIDAgent
)


class ByteTrackAgent:

    def __init__(
        self,
        confidence=0.35,
        image_size=640,
        general_confidence=0.35,
        general_image_size=640,
        leopard_confidence=0.10,
        leopard_image_size=1280,
        reid_similarity_threshold=0.85,
        reid_sample_interval=10,
        max_reid_gap_seconds=30,
        min_tracklet_frames=10,
        min_embedding_samples=2,
        embedding_retention_ratio=0.80,
        registry_path=None,
        evaluation_only=False
    ):

        self.confidence = confidence
        self.image_size = image_size

        self.general_confidence = general_confidence
        self.general_image_size = general_image_size

        self.leopard_confidence = leopard_confidence
        self.leopard_image_size = leopard_image_size

        self.reid_sample_interval = max(
            1,
            int(reid_sample_interval)
        )

        self.max_reid_gap_seconds = max(
            0,
            float(max_reid_gap_seconds)
        )

        self.min_tracklet_frames = max(
            1,
            int(min_tracklet_frames)
        )

        self.min_embedding_samples = max(
            1,
            int(min_embedding_samples)
        )

        self.embedding_retention_ratio = min(
            1.0,
            max(0.5, float(embedding_retention_ratio))
        )

        self.evaluation_only = bool(evaluation_only)

        if self.evaluation_only and registry_path is None:
            raise ValueError(
                "Read-only evaluation requires an explicit "
                "experimental registry_path."
            )

        self.detection_agent = MultiModelDetectionAgent(
            confidence=confidence,
            image_size=image_size
        )

        self.general_model = (
            self.detection_agent.general_model
        )

        self.leopard_model = (
            self.detection_agent.leopard_model
        )

        self.reid_agent = DINOv2ReIDAgent(
            similarity_threshold=reid_similarity_threshold,
            max_embeddings_per_animal=10,
            registry_path=registry_path
        )

        self.output_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "outputs"
            / "tracking"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.target_species = {
            "buffalo",
            "elephant",
            "rhino",
            "zebra",
            "leopard",
            "wolf",
            "dog"
        }

        self.id_prefixes = {
            "elephant": "ELE",
            "buffalo": "BUF",
            "rhino": "RHI",
            "zebra": "ZEB",
            "leopard": "LEP",
            "wolf": "WOL",
            "dog": "DOG"
        }

        self.model_colors = {
            "general_wildlife": (0, 255, 0),
            "leopard": (255, 0, 0),
            "wolf": (0, 0, 255),
            "dog": (255, 0, 255)
        }

        self._registry_modified = False

        print(
            "Multi-model ByteTrack + DINOv2 Re-ID initialized."
        )

        print(
            f"Re-ID threshold: "
            f"{self.reid_agent.similarity_threshold}"
        )

        print(
            f"Registry: {self.reid_agent.registry_path}"
        )

        print(
            f"Evaluation-only mode: {self.evaluation_only}"
        )

        print(
            f"Sampling interval: {self.reid_sample_interval}"
        )

        print(
            f"Minimum tracklet frames: {self.min_tracklet_frames}"
        )

        print(
            f"Minimum embedding samples: {self.min_embedding_samples}"
        )

    # --------------------------------------------------
    # CLASS NAME
    # --------------------------------------------------

    def _get_class_name(self, model, class_id):

        names = model.names

        if isinstance(names, dict):
            return str(
                names.get(class_id, class_id)
            ).lower()

        return str(
            names[class_id]
        ).lower()

    # --------------------------------------------------
    # MODEL TRACKING
    # --------------------------------------------------

    def _track_model(
        self,
        model,
        frame,
        model_name,
        confidence,
        image_size,
        allowed_species
    ):

        results = model.track(
            source=frame,
            tracker="bytetrack.yaml",
            persist=True,
            conf=confidence,
            imgsz=image_size,
            device=DEVICE,
            verbose=False,
            save=False
        )

        if not results:
            return []

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()

        tracker_ids = None

        if boxes.id is not None:
            tracker_ids = boxes.id.int().cpu().tolist()

        detections = []

        for index, class_id in enumerate(class_ids):

            class_name = self._get_class_name(
                model,
                class_id
            )

            if class_name not in allowed_species:
                continue

            bbox = [
                round(float(value), 2)
                for value in xyxy[index]
            ]

            detections.append({
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": float(confidences[index]),
                "bbox": bbox,
                "tracker_id": (
                    int(tracker_ids[index])
                    if tracker_ids is not None
                    else None
                ),
                "source_model": model_name
            })

        return detections

    # --------------------------------------------------
    # TRACKLET KEY
    # --------------------------------------------------

    @staticmethod
    def _tracklet_key(
        source_model,
        species,
        tracker_id
    ):

        return (
            source_model,
            species,
            tracker_id
        )

    @staticmethod
    def _tracklet_key_string(track_key):

        source, species, tracker_id = track_key

        return f"{source}|{species}|{tracker_id}"

    # --------------------------------------------------
    # EMBEDDING VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _normalize_embedding(embedding):

        if embedding is None:
            return None

        try:
            vector = np.asarray(
                embedding,
                dtype=np.float32
            )

            if vector.ndim != 1:
                return None

            if vector.size == 0:
                return None

            if not np.all(np.isfinite(vector)):
                return None

            norm = np.linalg.norm(vector)

            if norm <= 1e-8:
                return None

            return vector / norm

        except (ValueError, TypeError, FloatingPointError):
            return None

    # --------------------------------------------------
    # EMBEDDING SAMPLING
    # --------------------------------------------------

    def _sample_tracklet_embedding(
        self,
        frame,
        detection,
        track
    ):

        should_sample = (
            track["frames_seen"] == 1
            or (
                track["frames_seen"]
                % self.reid_sample_interval == 0
            )
        )

        if not should_sample:
            return

        embedding = self.reid_agent.extract_from_bbox(
            frame=frame,
            bbox=detection["bbox"]
        )

        vector = self._normalize_embedding(embedding)

        if vector is None:
            return

        track["_embedding_samples"].append(
            vector.astype(np.float32)
        )

    # --------------------------------------------------
    # ROBUST EMBEDDING AGGREGATION
    # --------------------------------------------------

    def _aggregate_embeddings(self, embeddings):

        if not embeddings:
            return None, 0

        vectors = []

        for embedding in embeddings:

            vector = self._normalize_embedding(
                embedding
            )

            if vector is not None:
                vectors.append(vector)

        if not vectors:
            return None, 0

        dimensions = {
            vector.shape[0]
            for vector in vectors
        }

        if len(dimensions) != 1:
            return None, 0

        matrix = np.stack(
            vectors,
            axis=0
        )

        if len(matrix) == 1:
            return matrix[0], 1

        similarity_matrix = matrix @ matrix.T

        average_similarities = (
            similarity_matrix.sum(axis=1)
            / len(matrix)
        )

        medoid_index = int(
            np.argmax(average_similarities)
        )

        medoid = matrix[medoid_index]

        medoid_similarities = matrix @ medoid

        ranked_indices = np.argsort(
            medoid_similarities
        )[::-1]

        keep_count = max(
            2,
            int(
                math.ceil(
                    len(matrix)
                    * self.embedding_retention_ratio
                )
            )
        )

        keep_count = min(
            keep_count,
            len(matrix)
        )

        selected = matrix[
            ranked_indices[:keep_count]
        ]

        mean_embedding = np.mean(
            selected,
            axis=0
        )

        mean_embedding = self._normalize_embedding(
            mean_embedding
        )

        if mean_embedding is None:
            return None, 0

        return (
            mean_embedding.astype(np.float32),
            keep_count
        )

    # --------------------------------------------------
    # TRACKLET QUALITY VALIDATION
    # --------------------------------------------------

    def _validate_tracklet_quality(
        self,
        track,
        embedding
    ):

        frame_count = track["frames_seen"]

        embedding_count = len(
            track["_embedding_samples"]
        )

        if frame_count < self.min_tracklet_frames:

            return {
                "eligible": False,
                "reason": "insufficient_tracklet_frames",
                "frame_count": frame_count,
                "embedding_count": embedding_count
            }

        if embedding is None:

            return {
                "eligible": False,
                "reason": "invalid_embedding",
                "frame_count": frame_count,
                "embedding_count": embedding_count
            }

        if embedding_count < self.min_embedding_samples:

            return {
                "eligible": False,
                "reason": "insufficient_embedding_samples",
                "frame_count": frame_count,
                "embedding_count": embedding_count
            }

        return {
            "eligible": True,
            "reason": "quality_approved",
            "frame_count": frame_count,
            "embedding_count": embedding_count
        }

    # --------------------------------------------------
    # REGISTRY LOOKUP
    # --------------------------------------------------

    def _get_registry_animal(self, animal_id):

        animals = self.reid_agent.registry.get(
            "animals",
            {}
        )

        return animals.get(animal_id)

    # --------------------------------------------------
    # SAME-VIDEO TRACKLET MATCHING
    # --------------------------------------------------

    def _match_previous_tracklet(
        self,
        species,
        embedding,
        current_track,
        processed_tracklets,
        claimed_ids,
        fps
    ):

        best_track = None
        best_similarity = -1.0

        current_start = current_track[
            "first_seen_frame"
        ]

        max_gap_frames = (
            self.max_reid_gap_seconds * fps
        )

        for previous_track in processed_tracklets:

            if previous_track["species"] != species:
                continue

            previous_end = previous_track[
                "last_seen_frame"
            ]

            if previous_end >= current_start:
                continue

            gap = current_start - previous_end

            if gap > max_gap_frames:
                continue

            previous_id = previous_track.get(
                "animal_id"
            )

            if not previous_id:
                continue

            if previous_id in claimed_ids:
                continue

            if "-LOCAL-" in previous_id:
                continue

            previous_embedding = previous_track.get(
                "_mean_embedding"
            )

            if previous_embedding is None:
                continue

            similarity = self.reid_agent.cosine_similarity(
                embedding,
                previous_embedding
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_track = previous_track

        if (
            best_track is not None
            and best_similarity
            >= self.reid_agent.similarity_threshold
        ):

            return (
                best_track["animal_id"],
                float(best_similarity)
            )

        return (
            None,
            max(float(best_similarity), 0.0)
        )

    # --------------------------------------------------
    # CLAIMED IDENTITIES
    # --------------------------------------------------

    @staticmethod
    def _get_claimed_ids(
        current_track,
        processed_tracklets
    ):

        current_start = current_track[
            "first_seen_frame"
        ]

        claimed_ids = set()

        for previous in processed_tracklets:

            previous_end = previous[
                "last_seen_frame"
            ]

            if previous_end < current_start:
                continue

            animal_id = previous.get(
                "animal_id"
            )

            if not animal_id:
                continue

            if "-LOCAL-" in animal_id:
                continue

            claimed_ids.add(animal_id)

        return claimed_ids

    # --------------------------------------------------
    # TEMPORARY IDENTITY
    # --------------------------------------------------

    def _create_temporary_id(
        self,
        species,
        local_counters
    ):

        local_counters[species] += 1

        prefix = self.id_prefixes.get(
            species,
            "UNK"
        )

        return (
            f"{prefix}-LOCAL-"
            f"{local_counters[species]:06d}"
        )

    # --------------------------------------------------
    # REGISTRY UPDATE
    # --------------------------------------------------

    def _update_registry_embedding(
        self,
        animal_id,
        embedding
    ):

        if self.evaluation_only:
            return False

        updated = self.reid_agent.update_registry(
            animal_id=animal_id,
            embedding=embedding
        )

        if updated:
            self._registry_modified = True

        return updated

    # --------------------------------------------------
    # ASSIGN TRACKLET IDENTITIES
    # --------------------------------------------------

    def _assign_tracklet_identities(
        self,
        tracks,
        fps
    ):

        sorted_tracks = sorted(
            tracks.items(),
            key=lambda item: (
                item[1]["first_seen_frame"],
                item[1]["last_seen_frame"]
            )
        )

        processed_tracklets = []

        local_counters = defaultdict(int)

        self._registry_modified = False

        diagnostics = {
            "quality_approved": 0,
            "rejected_short_tracklets": 0,
            "rejected_insufficient_samples": 0,
            "rejected_invalid_embeddings": 0,
            "registry_matches": 0,
            "same_video_matches": 0,
            "new_identities": 0,
            "temporary_identities": 0,
            "evaluation_unmatched": 0
        }

        for track_key, track in sorted_tracks:

            embedding, retained_samples = (
                self._aggregate_embeddings(
                    track["_embedding_samples"]
                )
            )

            track["_mean_embedding"] = embedding

            track["embedding_samples"] = len(
                track["_embedding_samples"]
            )

            track["aggregation_samples_used"] = (
                retained_samples
            )

            species = track["species"]

            quality = self._validate_tracklet_quality(
                track,
                embedding
            )

            track["quality_status"] = (
                "approved"
                if quality["eligible"]
                else "rejected"
            )

            track["quality_reason"] = quality["reason"]

            animal_id = None
            identity_status = None
            identity_similarity = 0.0
            registry_match_id = None

            if not quality["eligible"]:

                animal_id = self._create_temporary_id(
                    species,
                    local_counters
                )

                identity_status = "temporary_identity"

                diagnostics["temporary_identities"] += 1

                if quality["reason"] == "insufficient_tracklet_frames":

                    diagnostics[
                        "rejected_short_tracklets"
                    ] += 1

                elif quality["reason"] == "insufficient_embedding_samples":

                    diagnostics[
                        "rejected_insufficient_samples"
                    ] += 1

                else:

                    diagnostics[
                        "rejected_invalid_embeddings"
                    ] += 1

            else:

                diagnostics["quality_approved"] += 1

                claimed_ids = self._get_claimed_ids(
                    current_track=track,
                    processed_tracklets=processed_tracklets
                )

                # 1. Same-video matching.

                matched_id, same_video_similarity = (
                    self._match_previous_tracklet(
                        species=species,
                        embedding=embedding,
                        current_track=track,
                        processed_tracklets=processed_tracklets,
                        claimed_ids=claimed_ids,
                        fps=fps
                    )
                )

                if matched_id is not None:

                    animal_id = matched_id

                    identity_status = "same_video_reid"

                    identity_similarity = (
                        same_video_similarity
                    )

                    diagnostics["same_video_matches"] += 1

                    self._update_registry_embedding(
                        animal_id,
                        embedding
                    )

                else:

                    # 2. Match against persistent registry.
                    # match_identity returns (animal_id, similarity).

                    matched_id, registry_similarity = (
                        self.reid_agent.match_identity(
                            embedding=embedding,
                            species=species,
                            claimed_ids=claimed_ids
                        )
                    )

                    identity_similarity = float(
                        registry_similarity
                    )

                    if matched_id is not None:

                        animal_id = matched_id

                        registry_match_id = matched_id

                        identity_status = "registry_match"

                        diagnostics["registry_matches"] += 1

                        self._update_registry_embedding(
                            animal_id,
                            embedding
                        )

                    else:

                        # 3. Evaluation mode must never
                        # create or save a permanent identity.

                        if self.evaluation_only:

                            animal_id = self._create_temporary_id(
                                species,
                                local_counters
                            )

                            identity_status = (
                                "unmatched_evaluation"
                            )

                            diagnostics[
                                "evaluation_unmatched"
                            ] += 1

                            diagnostics[
                                "temporary_identities"
                            ] += 1

                        else:

                            # Normal tracking: create new identity.
                            # create_identity returns an ID string.

                            animal_id = (
                                self.reid_agent.create_identity(
                                    embedding=embedding,
                                    species=species
                                )
                            )

                            if animal_id is None:

                                animal_id = self._create_temporary_id(
                                    species,
                                    local_counters
                                )

                                identity_status = (
                                    "temporary_identity"
                                )

                                diagnostics[
                                    "temporary_identities"
                                ] += 1

                            else:

                                identity_status = "new_identity"

                                diagnostics[
                                    "new_identities"
                                ] += 1

                                self._registry_modified = True

            track["animal_id"] = animal_id

            track["identity_status"] = identity_status

            track["identity_similarity"] = round(
                float(identity_similarity),
                4
            )

            track["registry_match_id"] = registry_match_id

            track["tracklet_key"] = (
                self._tracklet_key_string(track_key)
            )

            processed_tracklets.append(track)

        return processed_tracklets, diagnostics

    # --------------------------------------------------
    # UPDATE FRAME DETECTIONS
    # --------------------------------------------------

    def _update_frame_detections(
        self,
        frame_detections,
        tracks
    ):

        identity_mapping = {}

        for track_key, track in tracks.items():

            identity_mapping[
                self._tracklet_key_string(track_key)
            ] = track["animal_id"]

        for frame_record in frame_detections:

            for detection in frame_record["detections"]:

                tracklet_key = detection.get(
                    "tracklet_key"
                )

                if tracklet_key is not None:

                    detection["animal_id"] = (
                        identity_mapping.get(
                            tracklet_key,
                            "UNTRACKED"
                        )
                    )

                detection.pop(
                    "tracklet_key",
                    None
                )

        return frame_detections

    # --------------------------------------------------
    # DRAW DETECTIONS
    # --------------------------------------------------

    def _draw_detections(
        self,
        frame,
        detections
    ):

        for detection in detections:

            x1, y1, x2, y2 = map(
                int,
                detection["bbox"]
            )

            species = detection["species"]

            confidence = detection["confidence"]

            source = detection["source_model"]

            color = self.model_colors.get(
                source,
                (255, 255, 255)
            )

            animal_id = detection.get(
                "animal_id",
                "UNTRACKED"
            )

            label = (
                f"{animal_id} | "
                f"{species} | "
                f"{confidence:.2f}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        return frame

    # --------------------------------------------------
    # RENDER FINAL VIDEO
    # --------------------------------------------------

    def _render_output_video(
        self,
        video_path,
        output_path,
        frame_detections,
        fps,
        width,
        height
    ):

        capture = cv2.VideoCapture(
            str(video_path)
        )

        if not capture.isOpened():
            raise RuntimeError(
                "Could not reopen input video for rendering."
            )

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():

            capture.release()

            raise RuntimeError(
                "Could not create final annotated video."
            )

        detections_by_frame = {
            record["frame"]: record["detections"]
            for record in frame_detections
        }

        frame_index = 0

        try:

            while True:

                success, frame = capture.read()

                if not success:
                    break

                frame_index += 1

                detections = detections_by_frame.get(
                    frame_index,
                    []
                )

                annotated_frame = self._draw_detections(
                    frame,
                    detections
                )

                writer.write(annotated_frame)

        finally:

            capture.release()
            writer.release()

    # --------------------------------------------------
    # JSON-SAFE TRACK DATA
    # --------------------------------------------------

    @staticmethod
    def _prepare_track_report(tracks):

        report = []

        for track in tracks:

            report.append({
                "animal_id": track["animal_id"],
                "tracker_id": track["tracker_id"],
                "species": track["species"],
                "source_model": track["source_model"],
                "first_seen_frame": track["first_seen_frame"],
                "last_seen_frame": track["last_seen_frame"],
                "first_seen_seconds": track["first_seen_seconds"],
                "last_seen_seconds": track["last_seen_seconds"],
                "frames_seen": track["frames_seen"],
                "max_confidence": track["max_confidence"],
                "embedding_samples": track["embedding_samples"],
                "aggregation_samples_used": (
                    track["aggregation_samples_used"]
                ),
                "quality_status": track["quality_status"],
                "quality_reason": track["quality_reason"],
                "identity_status": track["identity_status"],
                "identity_similarity": track["identity_similarity"],
                "registry_match_id": track["registry_match_id"],
                "tracklet_key": track["tracklet_key"]
            })

        return report

    # --------------------------------------------------
    # SAVE EVALUATION REPORT
    # --------------------------------------------------

    def _save_evaluation_report(
        self,
        video_path,
        summary,
        diagnostics,
        tracks
    ):

        report_path = (
            self.output_dir
            / f"{video_path.stem}_reid_evaluation.json"
        )

        report = {
            "video": video_path.name,
            "evaluation_only": self.evaluation_only,
            "registry_path": str(
                self.reid_agent.registry_path
            ),
            "similarity_threshold": (
                self.reid_agent.similarity_threshold
            ),
            "registry_modified": self._registry_modified,
            "summary": summary,
            "diagnostics": diagnostics,
            "tracks": self._prepare_track_report(tracks)
        }

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        return report_path

    # --------------------------------------------------
    # MAIN VIDEO TRACKING
    # --------------------------------------------------

    def track_video(self, video_path):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        capture = cv2.VideoCapture(
            str(video_path)
        )

        if not capture.isOpened():
            raise ValueError(
                f"Could not open video: {video_path}"
            )

        fps = capture.get(
            cv2.CAP_PROP_FPS
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            fps = 25.0

        output_path = (
            self.output_dir
            / f"{video_path.stem}_multi_model_reid.mp4"
        )

        # Reset independent model tracker states.
        self.general_model.predictor = None
        self.leopard_model.predictor = None
        self.detection_agent.wolf_model.predictor = None
        self.detection_agent.dog_model.predictor = None

        tracks = {}
        frame_detections = []

        frame_index = 0
        untracked_detections = 0

        print("\nStarting video processing...")

        try:

            while True:

                success, frame = capture.read()

                if not success:
                    break

                frame_index += 1

                general_detections = self._track_model(
                    model=self.general_model,
                    frame=frame,
                    model_name="general_wildlife",
                    confidence=self.general_confidence,
                    image_size=self.general_image_size,
                    allowed_species={
                        "buffalo",
                        "elephant",
                        "rhino",
                        "zebra"
                    }
                )

                leopard_detections = self._track_model(
                    model=self.leopard_model,
                    frame=frame,
                    model_name="leopard",
                    confidence=self.leopard_confidence,
                    image_size=self.leopard_image_size,
                    allowed_species={
                        "leopard"
                    }
                )

                wolf_detections = self._track_model(
                    model=self.detection_agent.wolf_model,
                    frame=frame,
                    model_name="wolf",
                    confidence=self.confidence,
                    image_size=self.image_size,
                    allowed_species={"wolf"}
                )

                dog_detections = self._track_model(
                    model=self.detection_agent.dog_model,
                    frame=frame,
                    model_name="dog",
                    confidence=self.confidence,
                    image_size=self.image_size,
                    allowed_species={"dog"}
                )

                all_detections = (
                    general_detections
                    + leopard_detections
                    + wolf_detections
                    + dog_detections
                )

                current_frame_detections = []

                for detection in all_detections:

                    species = detection["class_name"]
                    tracker_id = detection["tracker_id"]
                    confidence = detection["confidence"]
                    bbox = detection["bbox"]
                    source_model = detection["source_model"]

                    if tracker_id is None:

                        untracked_detections += 1

                        current_frame_detections.append({
                            "animal_id": "UNTRACKED",
                            "tracker_id": None,
                            "species": species,
                            "confidence": round(confidence, 4),
                            "bbox": bbox,
                            "source_model": source_model,
                            "tracklet_key": None
                        })

                        continue

                    track_key = self._tracklet_key(
                        source_model,
                        species,
                        tracker_id
                    )

                    if track_key not in tracks:

                        tracks[track_key] = {
                            "animal_id": None,
                            "tracker_id": tracker_id,
                            "species": species,
                            "source_model": source_model,
                            "first_seen_frame": frame_index,
                            "last_seen_frame": frame_index,
                            "first_seen_seconds": round(
                                (frame_index - 1) / fps,
                                2
                            ),
                            "last_seen_seconds": round(
                                (frame_index - 1) / fps,
                                2
                            ),
                            "frames_seen": 0,
                            "max_confidence": 0.0,
                            "best_bbox": bbox,
                            "_embedding_samples": [],
                            "_mean_embedding": None
                        }

                    track = tracks[track_key]

                    track["last_seen_frame"] = frame_index

                    track["last_seen_seconds"] = round(
                        (frame_index - 1) / fps,
                        2
                    )

                    track["frames_seen"] += 1

                    if confidence > track["max_confidence"]:

                        track["max_confidence"] = confidence
                        track["best_bbox"] = bbox

                    self._sample_tracklet_embedding(
                        frame=frame,
                        detection=detection,
                        track=track
                    )

                    tracklet_key = (
                        self._tracklet_key_string(
                            track_key
                        )
                    )

                    current_frame_detections.append({
                        "animal_id": None,
                        "tracker_id": tracker_id,
                        "species": species,
                        "confidence": round(confidence, 4),
                        "bbox": bbox,
                        "source_model": source_model,
                        "tracklet_key": tracklet_key
                    })

                if current_frame_detections:

                    frame_detections.append({
                        "frame": frame_index,
                        "timestamp_seconds": round(
                            (frame_index - 1) / fps,
                            2
                        ),
                        "detections": current_frame_detections
                    })

                if frame_index % 100 == 0:

                    print(
                        f"Processed {frame_index}/{total_frames} frames"
                    )

        finally:
            capture.release()

        print("\nDetection and tracking completed.")
        print("\nAssigning tracklet identities...")

        unique_tracks, reid_diagnostics = (
            self._assign_tracklet_identities(
                tracks=tracks,
                fps=fps
            )
        )

        frame_detections = self._update_frame_detections(
            frame_detections=frame_detections,
            tracks=tracks
        )

        # In evaluation mode, this block is intentionally skipped.
        if self._registry_modified and not self.evaluation_only:

            self.reid_agent.save()

            print("Animal registry updated.")

        else:

            print(
                "Registry baseline preserved."
            )

        persistent_ids = set()
        temporary_ids = set()

        species_animals = defaultdict(set)
        species_tracklets = defaultdict(int)

        for track in unique_tracks:

            animal_id = track["animal_id"]
            species = track["species"]

            species_tracklets[species] += 1

            if "-LOCAL-" in animal_id:
                temporary_ids.add(animal_id)
            else:
                persistent_ids.add(animal_id)

                species_animals[species].add(
                    animal_id
                )

            track["max_confidence"] = round(
                track["max_confidence"],
                4
            )

        species_counts = {
            species: len(animal_ids)
            for species, animal_ids in species_animals.items()
        }

        registry_summary = (
            self.reid_agent.get_registry_summary()
        )

        summary = {
            "unique_animals": len(persistent_ids),
            "unique_tracklets": len(unique_tracks),
            "temporary_identities": len(temporary_ids),
            "species_counts": species_counts,
            "species_tracklet_counts": dict(species_tracklets),
            "untracked_detections": untracked_detections,
            "registry_animals": registry_summary["total_animals"],
            "registry_species_counts": (
                registry_summary["species_counts"]
            )
        }

        print("\nRendering final annotated video...")

        self._render_output_video(
            video_path=video_path,
            output_path=output_path,
            frame_detections=frame_detections,
            fps=fps,
            width=width,
            height=height
        )

        report_path = self._save_evaluation_report(
            video_path=video_path,
            summary=summary,
            diagnostics=reid_diagnostics,
            tracks=unique_tracks
        )

        print("\n========== RE-ID DIAGNOSTICS ==========")

        for key, value in reid_diagnostics.items():
            print(f"{key}: {value}")

        print("\n========== VIDEO RESULTS ==========")

        print("Unique tracklets:", len(unique_tracks))
        print("Persistent identities:", len(persistent_ids))
        print("Temporary identities:", len(temporary_ids))
        print("Registry animals:", registry_summary["total_animals"])
        print("Registry modified:", self._registry_modified)
        print("Output video:", output_path)
        print("Evaluation report:", report_path)

        return {
            "status": "success",
            "video": video_path.name,
            "tracking_algorithm": "ByteTrack",
            "reidentification_algorithm": "DINOv2 ViT-B/14",
            "evaluation_only": self.evaluation_only,

            "reid_configuration": {
                "similarity_threshold": (
                    self.reid_agent.similarity_threshold
                ),
                "sample_interval_frames": (
                    self.reid_sample_interval
                ),
                "max_gap_seconds": (
                    self.max_reid_gap_seconds
                ),
                "minimum_tracklet_frames": (
                    self.min_tracklet_frames
                ),
                "minimum_embedding_samples": (
                    self.min_embedding_samples
                ),
                "embedding_retention_ratio": (
                    self.embedding_retention_ratio
                )
            },

            "video_info": {
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "processed_frames": frame_index,
                "duration_seconds": round(
                    frame_index / fps,
                    2
                )
            },

            "summary": summary,
            "reid_diagnostics": reid_diagnostics,
            "tracks": self._prepare_track_report(unique_tracks),
            "frame_detections": frame_detections,
            "registry_path": registry_summary["registry_path"],
            "registry_modified": self._registry_modified,
            "output_video": str(output_path),
            "evaluation_report": str(report_path)
        }
