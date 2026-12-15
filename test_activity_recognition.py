
import argparse
import json
from pathlib import Path

from app.agents.activity_recognition_agent import (
    WildlifeActivityRecognitionAgent
)


def main():

    parser = argparse.ArgumentParser(
        description="Test wildlife activity recognition."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to ByteTrack tracking JSON."
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:
        tracking_result = json.load(file)

    agent = WildlifeActivityRecognitionAgent()

    video_name = tracking_result.get(
        "video",
        input_path.stem
    )

    result = agent.process_tracking_result(
        tracking_result=tracking_result,
        video_name=video_name
    )

    print("\n========== ANIMAL ACTIVITY RESULTS ==========")

    for animal in result["animals"].values():

        print(
            f'{animal["animal_id"]} | '
            f'{animal["species"]} | '
            f'{animal["dominant_activity"]} | '
            f'Observations: {animal["observations"]} | '
            f'Average speed: '
            f'{animal["average_speed_body_lengths_per_second"]}'
        )

    print("\n========== ACTIVITY EVENTS ==========")

    for event in result["events"]:
        print(event)

    print("\nTest completed successfully.")


if __name__ == "__main__":
    main()
