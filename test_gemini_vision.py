
import sys
import json

from app.agents.gemini_vision_agent import GeminiVisionAgent


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_gemini_vision.py path_to_image")
        return

    image_path = sys.argv[1]

    agent = GeminiVisionAgent()

    result = agent.analyze_image(image_path)

    print("\n========== GEMINI VISION RESULT ==========\n")
    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
