
import json
import mimetypes
import time
from pathlib import Path

from google import genai
from google.genai import types

from app.config import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL
)

from app.schemas.vision import VisionAssessment


class GeminiVisionAgent:

    def __init__(self):
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is missing")

        self.client = genai.Client(api_key=GOOGLE_API_KEY)

        self.models = [
            GEMINI_MODEL,
            GEMINI_FALLBACK_MODEL
        ]

    def analyze_image(self, image_path: str) -> dict:

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        mime_type, _ = mimetypes.guess_type(path.name)

        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError("Unsupported image format")

        image_part = types.Part.from_bytes(
            data=path.read_bytes(),
            mime_type=mime_type
        )

        prompt = """
        You are a wildlife visual intelligence agent.

        Analyze the supplied image.

        Identify:
        1. Visible animal species.
        2. Physical features.
        3. Visually supported activities.
        4. Habitat and surroundings.
        5. Possible environmental or human-wildlife risks.

        Rules:
        - Never invent animals.
        - Mention uncertainty.
        - Do not generate bounding boxes.
        - Do not claim individual animal identity.
        - Do not infer aggression without visual evidence.
        """

        errors = []

        for model_name in self.models:

            for attempt in range(2):

                try:
                    print(
                        f"Trying {model_name}, attempt {attempt + 1}"
                    )

                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=[prompt, image_part],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=VisionAssessment
                        )
                    )

                    if not response.text:
                        raise RuntimeError("Empty Gemini response")

                    result = VisionAssessment.model_validate_json(
                        response.text
                    )

                    return {
                        "model_used": model_name,
                        "status": "success",
                        "assessment": result.model_dump()
                    }

                except Exception as error:

                    errors.append(
                        f"{model_name}: {str(error)}"
                    )

                    print(f"Model error: {error}")

                    if attempt == 0:
                        time.sleep(3)

        raise RuntimeError(
            "All Gemini models failed:\n" +
            "\n".join(errors)
        )