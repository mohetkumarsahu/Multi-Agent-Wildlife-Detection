
import json
import sys
from pathlib import Path

from app.agents.behavior_event_agent import (
    WildlifeBehaviorEventAgent,
)


def main():

    if len(sys.argv) < 2:
        print(
            'Usage: python test_behavior.py "data\\test_video.mp4"'
        )
        return

    video_path = Path(sys.argv[1])

    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return

    print("\nInitializing Wildlife Behavior Agent...")

    agent = WildlifeBehaviorEventAgent(
        sample_interval=1,
        stationary_threshold=0.15,
        walking_threshold=1.5,
        running_threshold=3.0,
        direction_change_threshold=100.0,
        acceleration_threshold=1.5,
        disappearance_seconds=2.0,
        event_cooldown=3.0,
    )

    print("Processing video...")
    print("This may take some time on CPU.\n")

    result = agent.process_video(video_path)

    print("\n========== BEHAVIOR DETECTION RESULT ==========\n")

    print(
        json.dumps(
            result,
            indent=4,
        )
    )

    print("\n===============================================\n")

    print("Behavior analysis completed.")

    print(
        "\nAnnotated video:",
        result["outputs"]["annotated_video"],
    )

    print(
        "\nEvent report:",
        result["outputs"]["event_report"],
    )


if __name__ == "__main__":
    main()
