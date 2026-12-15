
import argparse
import hashlib
import json
import sys
from pathlib import Path

from app.agents.tracking_agent import ByteTrackAgent


BASE_DIR = Path(__file__).resolve().parent

REGISTRY_PATH = (
    BASE_DIR
    / "data"
    / "registry"
    / "experiments"
    / "animal_registry_test.json"
)


def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():

    parser = argparse.ArgumentParser(
        description="Read-only cross-video wildlife Re-ID evaluation"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to the second wildlife video"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85
    )

    parser.add_argument(
        "--sample-interval",
        type=int,
        default=10
    )

    args = parser.parse_args()

    video_path = Path(args.video)

    if not video_path.is_absolute():
        video_path = BASE_DIR / video_path

    video_path = video_path.resolve()

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Experimental registry not found: {REGISTRY_PATH}"
        )

    print("\n========== CROSS-VIDEO RE-ID TEST ==========")

    print("Test video:", video_path)
    print("Registry:", REGISTRY_PATH)

    registry_hash_before = calculate_sha256(
        REGISTRY_PATH
    )

    print(
        "\nRegistry SHA256 before:",
        registry_hash_before
    )

    print("\nInitializing evaluation agent...")

    agent = ByteTrackAgent(
        reid_similarity_threshold=args.threshold,
        reid_sample_interval=args.sample_interval,
        min_tracklet_frames=10,
        min_embedding_samples=2,
        embedding_retention_ratio=0.80,

        registry_path=str(REGISTRY_PATH),

        evaluation_only=True
    )

    initial_animal_count = len(
        agent.reid_agent.registry["animals"]
    )

    print(
        "Baseline registered animals:",
        initial_animal_count
    )

    print("\nStarting cross-video evaluation...")

    result = agent.track_video(
        str(video_path)
    )

    registry_hash_after = calculate_sha256(
        REGISTRY_PATH
    )

    registry_unchanged = (
        registry_hash_before == registry_hash_after
    )

    final_animal_count = len(
        agent.reid_agent.registry["animals"]
    )

    tracks = result["tracks"]

    approved_tracks = [
        track
        for track in tracks
        if track["quality_status"] == "approved"
    ]

    matched_tracks = [
        track
        for track in approved_tracks
        if track["identity_status"] in {
            "registry_match",
            "same_video_reid"
        }
    ]

    unmatched_tracks = [
        track
        for track in approved_tracks
        if track["identity_status"] == "unmatched_evaluation"
    ]

    track_results = []

    for track in tracks:

        track_results.append({
            "animal_id": track["animal_id"],
            "species": track["species"],
            "tracker_id": track["tracker_id"],
            "frames_seen": track["frames_seen"],
            "quality_status": track["quality_status"],
            "quality_reason": track["quality_reason"],
            "embedding_samples": track["embedding_samples"],
            "identity_status": track["identity_status"],
            "matched_registry_id": track["registry_match_id"],
            "similarity": track["identity_similarity"],
            "source_model": track["source_model"]
        })

    evaluation = {
        "video": video_path.name,
        "registry": str(REGISTRY_PATH),
        "evaluation_only": True,
        "threshold": args.threshold,

        "registry_integrity": {
            "sha256_before": registry_hash_before,
            "sha256_after": registry_hash_after,
            "unchanged": registry_unchanged,
            "animal_count_before": initial_animal_count,
            "animal_count_after": final_animal_count
        },

        "metrics": {
            "total_tracklets": len(tracks),
            "quality_approved_tracklets": len(approved_tracks),
            "matched_tracklets": len(matched_tracks),
            "unmatched_tracklets": len(unmatched_tracks),
            "match_rate": (
                round(
                    len(matched_tracks) / len(approved_tracks),
                    4
                )
                if approved_tracks
                else 0.0
            )
        },

        "reid_diagnostics": result["reid_diagnostics"],

        "track_results": track_results
    }

    report_path = (
        BASE_DIR
        / "data"
        / "outputs"
        / "tracking"
        / f"{video_path.stem}_cross_video_evaluation.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4
        )

    print("\n========== EVALUATION SUMMARY ==========")

    print(
        "Total tracklets:",
        len(tracks)
    )

    print(
        "Approved tracklets:",
        len(approved_tracks)
    )

    print(
        "Registry matches:",
        len(matched_tracks)
    )

    print(
        "Unmatched approved tracklets:",
        len(unmatched_tracks)
    )

    print(
        "Match rate:",
        evaluation["metrics"]["match_rate"]
    )

    print(
        "Registry unchanged:",
        registry_unchanged
    )

    print(
        "Registry animals before:",
        initial_animal_count
    )

    print(
        "Registry animals after:",
        final_animal_count
    )

    print("\n========== TRACKLET MATCH RESULTS ==========")

    for track in track_results:

        print(
            f"{track['species']:10} | "
            f"{track['identity_status']:22} | "
            f"ID: {track['matched_registry_id'] or track['animal_id']} | "
            f"Similarity: {track['similarity']:.4f} | "
            f"Frames: {track['frames_seen']}"
        )

    print("\nEvaluation report:", report_path)

    if not registry_unchanged:

        print(
            "\nWARNING: Registry file changed during evaluation."
        )

        sys.exit(1)

    if agent._registry_modified:

        print(
            "WARNING: Agent unexpectedly marked registry as modified."
        )

        sys.exit(1)

    print(
        "\nCROSS-VIDEO EVALUATION COMPLETED."
    )

    print(
        "Experimental baseline registry preserved."
    )


if __name__ == "__main__":
    main()
