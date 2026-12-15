
import json
import sys

from app.agents.tracking_agent import ByteTrackAgent


def main():
    if len(sys.argv) < 2:
        print(
            'Usage: python test_tracking.py "data/test_video.mp4"'
        )
        return

    video_path = sys.argv[1]

    agent = ByteTrackAgent()
    result = agent.track_video(video_path)

    print("\n========== TRACKING RESULT ==========\n")
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
