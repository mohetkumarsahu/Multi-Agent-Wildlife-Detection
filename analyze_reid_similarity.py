
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_REPORT = Path(
    "data/outputs/tracking/"
    "test_video3_cross_video_evaluation.json"
)

DEFAULT_OUTPUT = Path("data/outputs/analysis")

THRESHOLDS = [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98]


def load_report(path):
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_statistics(values):
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std_dev": None,
        }

    return {
        "count": len(values),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "std_dev": round(
            statistics.stdev(values), 4
        ) if len(values) > 1 else 0.0,
    }


def analyze_group(tracklets):
    scores = [
        float(item["similarity"])
        for item in tracklets
        if item.get("similarity") is not None
        and item.get("quality_status") == "approved"
    ]

    return {
        "tracklets": len(tracklets),
        "score_statistics": calculate_statistics(scores),
        "threshold_counts": {
            str(threshold): sum(
                score >= threshold for score in scores
            )
            for threshold in THRESHOLDS
        },
    }


def export_csv(tracklets, output_path):
    fields = [
        "animal_id",
        "species",
        "tracker_id",
        "frames_seen",
        "quality_status",
        "quality_reason",
        "embedding_samples",
        "identity_status",
        "matched_registry_id",
        "similarity",
        "source_model",
    ]

    with output_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(tracklets)



def create_chart(tracklets, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-GUI backend for Windows

        import matplotlib.pyplot as plt

    except ImportError:
        print(
            "\nMatplotlib not installed. "
            "Skipping chart generation."
        )
        return False

    categories = {
        "registry_match": "Registry matches",
        "same_video_reid": "Same-video matches",
        "unmatched_evaluation": "Unmatched",
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    plotted = False

    for status, label in categories.items():

        scores = [
            float(item["similarity"])
            for item in tracklets
            if item.get("identity_status") == status
            and item.get("quality_status") == "approved"
            and item.get("similarity") is not None
        ]

        if scores:
            ax.hist(
                scores,
                bins=15,
                alpha=0.55,
                label=label,
            )
            plotted = True

    ax.axvline(
        0.85,
        linestyle="--",
        label="Current threshold (0.85)",
    )

    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of tracklets")
    ax.set_title("Wildlife Re-ID Similarity Distribution")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    if plotted:
        fig.savefig(output_path, dpi=160)
        print(f"\nChart saved: {output_path}")
    else:
        print("\nNo approved similarity scores to plot.")

    plt.close(fig)

    return plotted


def main():
    parser = argparse.ArgumentParser(
        description="Analyze wildlife Re-ID evaluation results."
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
    tracklets = report.get("track_results", [])

    if not tracklets:
        raise ValueError("No track_results found in report.")

    args.output.mkdir(parents=True, exist_ok=True)

    approved = [
        item for item in tracklets
        if item.get("quality_status") == "approved"
    ]

    rejected = [
        item for item in tracklets
        if item.get("quality_status") != "approved"
    ]

    # Separate approved tracklets by identity status.
    status_groups = defaultdict(list)

    for item in approved:
        status_groups[
            item.get("identity_status", "unknown")
        ].append(item)

    # Separate approved tracklets by species.
    species_groups = defaultdict(list)

    for item in approved:
        species_groups[
            item.get("species", "unknown")
        ].append(item)

    analysis = {
        "source_report": str(args.report),
        "video": report.get("video"),
        "current_threshold": report.get("threshold"),
        "registry_integrity": report.get("registry_integrity"),
        "overview": {
            "total_tracklets": len(tracklets),
            "approved_tracklets": len(approved),
            "rejected_tracklets": len(rejected),
            "approved_identity_status_counts": dict(
                Counter(
                    item.get("identity_status")
                    for item in approved
                )
            ),
        },
        "identity_status_analysis": {},
        "species_analysis": {},
        "all_approved_scores": analyze_group(approved),
    }

    for status, items in sorted(status_groups.items()):
        analysis["identity_status_analysis"][status] = (
            analyze_group(items)
        )

    for species, items in sorted(species_groups.items()):
        analysis["species_analysis"][species] = (
            analyze_group(items)
        )

    # Verify report's registry integrity information.
    integrity = report.get("registry_integrity", {})

    analysis["registry_check"] = {
        "unchanged": integrity.get("unchanged"),
        "animal_count_before": integrity.get(
            "animal_count_before"
        ),
        "animal_count_after": integrity.get(
            "animal_count_after"
        ),
        "sha256_before": integrity.get("sha256_before"),
        "sha256_after": integrity.get("sha256_after"),
    }

    json_path = args.output / "reid_similarity_analysis.json"
    csv_path = args.output / "reid_tracklet_scores.csv"
    chart_path = args.output / "reid_similarity_distribution.png"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(analysis, file, indent=4)

    export_csv(tracklets, csv_path)
    create_chart(tracklets, chart_path)

    print("\n========== RE-ID SIMILARITY ANALYSIS ==========")

    print(f"Video: {report.get('video')}")
    print(f"Total tracklets: {len(tracklets)}")
    print(f"Approved: {len(approved)}")
    print(f"Rejected: {len(rejected)}")

    print("\n========== IDENTITY STATUS ==========")

    for status, items in sorted(status_groups.items()):
        stats = analyze_group(items)["score_statistics"]

        print(
            f"{status:25} "
            f"Count: {stats['count']:3} | "
            f"Mean: {str(stats['mean']):>7} | "
            f"Min: {str(stats['min']):>7} | "
            f"Max: {str(stats['max']):>7}"
        )

    print("\n========== SPECIES ANALYSIS ==========")

    for species, items in sorted(species_groups.items()):
        stats = analyze_group(items)["score_statistics"]

        print(
            f"{species:15} "
            f"Count: {stats['count']:3} | "
            f"Mean: {str(stats['mean']):>7} | "
            f"Median: {str(stats['median']):>7}"
        )

    print("\n========== THRESHOLD ANALYSIS ==========")

    for threshold, count in analysis[
        "all_approved_scores"
    ]["threshold_counts"].items():

        print(
            f"Similarity >= {threshold}: "
            f"{count}/{len(approved)}"
        )

    print("\n========== REGISTRY INTEGRITY ==========")

    print(
        "Registry unchanged:",
        integrity.get("unchanged"),
    )

    print(
        "Animals before:",
        integrity.get("animal_count_before"),
    )

    print(
        "Animals after:",
        integrity.get("animal_count_after"),
    )

    print("\n========== OUTPUT FILES ==========")
    print(f"JSON:  {json_path}")
    print(f"CSV:   {csv_path}")

    if chart_path.exists():
        print(f"Chart: {chart_path}")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
