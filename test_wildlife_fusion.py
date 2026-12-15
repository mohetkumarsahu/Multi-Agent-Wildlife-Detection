
import json
import sys

from app.agents.wildlife_fusion_agent import WildlifeFusionAgent


def main():

    if len(sys.argv) < 2:
        print(
            "Usage: python test_wildlife_fusion.py image_path"
        )
        return

    image_path = sys.argv[1]

    agent = WildlifeFusionAgent()

    result = agent.analyze(image_path)

    print("\n========== WILDLIFE FUSION RESULT ==========\n")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
