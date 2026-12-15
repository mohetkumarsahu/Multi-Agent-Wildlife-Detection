
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


DEFAULT_REPORT = Path(
    "data/outputs/tracking/"
    "test_video3_cross_video_evaluation.json"
)

DEFAULT_OUTPUT = Path(
    "data/outputs/identity_verification"
)

CSV_FIELDS = [
    "video",
    "animal_id",
    "species",
    "tracker_id",
    "frames_seen",
    "embedding_samples",
    "quality_status",
    "quality_reason",
    "identity_status",
    "proposed_identity",
    "similarity",
    "source_model",
    "verification_eligible",
    "ground_truth_identity",
    "identity_verdict",
    "reviewer_notes",
]


def load_report(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_proposed_identity(tracklet):
    status = tracklet.get("identity_status")

    if status == "registry_match":
        return tracklet.get("matched_registry_id")

    if status == "same_video_reid":
        # This is the identity assigned by same-video matching.
        return tracklet.get("animal_id")

    return ""


def build_rows(report):
    rows = []

    for tracklet in report.get("track_results", []):
        quality = tracklet.get("quality_status", "unknown")
        identity_status = tracklet.get(
            "identity_status", "unknown"
        )

        eligible = (
            quality == "approved"
            and identity_status in {
                "registry_match",
                "same_video_reid",
                "unmatched_evaluation",
            }
        )

        row = {
            "video": report.get("video", ""),
            "animal_id": tracklet.get("animal_id", ""),
            "species": tracklet.get("species", ""),
            "tracker_id": tracklet.get("tracker_id", ""),
            "frames_seen": tracklet.get("frames_seen", 0),
            "embedding_samples": tracklet.get(
                "embedding_samples", 0
            ),
            "quality_status": quality,
            "quality_reason": tracklet.get(
                "quality_reason", ""
            ),
            "identity_status": identity_status,
            "proposed_identity": get_proposed_identity(
                tracklet
            ),
            "similarity": tracklet.get("similarity", 0.0),
            "source_model": tracklet.get("source_model", ""),
            "verification_eligible": eligible,

            # Complete these fields during manual review.
            "ground_truth_identity": "",
            "identity_verdict": "unknown",
            "reviewer_notes": "",
        }

        rows.append(row)

    return rows


def save_csv(rows, path):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a manual identity verification dataset "
            "from a wildlife Re-ID evaluation report."
        )
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    report = load_report(args.report)
    rows = build_rows(report)

    if not rows:
        raise ValueError(
            "No tracklets found in the evaluation report."
        )

    args.output.mkdir(parents=True, exist_ok=True)

    csv_path = (
        args.output / "identity_verification_dataset.csv"
    )

    json_path = (
        args.output / "identity_verification_manifest.json"
    )

    save_csv(rows, csv_path)

    status_counts = Counter(
        row["identity_status"] for row in rows
    )

    species_counts = Counter(
        row["species"] for row in rows
    )

    eligible_rows = [
        row for row in rows
        if row["verification_eligible"]
    ]

    registry_integrity = report.get(
        "registry_integrity", {}
    )

    manifest = {
        "source_report": str(args.report),
        "video": report.get("video"),
        "current_threshold": report.get("threshold"),
        "total_tracklets": len(rows),
        "verification_eligible": len(eligible_rows),
        "excluded_tracklets": (
            len(rows) - len(eligible_rows)
        ),
        "identity_status_counts": dict(status_counts),
        "species_counts": dict(species_counts),
        "registry_integrity": registry_integrity,
        "annotation_instructions": {
            "ground_truth_identity": (
                "Enter the independently verified animal ID. "
                "Leave blank if unknown."
            ),
            "identity_verdict": (
                "Use same if the proposed identity is correct; "
                "different if it is incorrect; unknown if "
                "there is insufficient evidence."
            ),
            "reviewer_notes": (
                "Record visual evidence or reason for uncertainty."
            ),
        },
        "important_limitations": [
            "The source report does not contain ground-truth labels.",
            "Similarity scores alone do not prove identity.",
            "Unmatched tracklets have no proposed registry identity.",
            "Manual verification is required before accuracy metrics."
        ],
    }

    with json_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=4)

    print("\n========== IDENTITY DATASET BUILDER ==========")

    print("Source video:", report.get("video"))
    print("Total tracklets:", len(rows))
    print("Verification eligible:", len(eligible_rows))
    print(
        "Excluded:",
        len(rows) - len(eligible_rows)
    )

    print("\n========== IDENTITY STATUS ==========")

    for status, count in sorted(status_counts.items()):
        print(f"{status:25} {count}")

    print("\n========== SPECIES ==========")

    for species, count in sorted(species_counts.items()):
        print(f"{species:25} {count}")

    print("\n========== REGISTRY INTEGRITY ==========")

    print(
        "Registry unchanged in source report:",
        registry_integrity.get("unchanged")
    )

    print(
        "Registry animals:",
        registry_integrity.get("animal_count_before"),
        "->",
        registry_integrity.get("animal_count_after"),
    )

    print("\n========== OUTPUT FILES ==========")
    print("CSV:", csv_path)
    print("JSON:", json_path)

    print("\nDataset created successfully.")
    print(
        "No registry records were read or modified by this builder."
    )


if __name__ == "__main__":
    main()
