
import json
import sys

from app.agents.segmentation_agent import (
    WildlifeSegmentationAgent
)


def main():

    if len(sys.argv) < 2:
        print("Usage: python test_segmentation.py image_path")
        return

    image_path = sys.argv[1]

    agent = WildlifeSegmentationAgent()

    result = agent.segment(image_path)

    print("\n========== SEGMENTATION RESULT ==========\n")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
