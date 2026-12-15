
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOv2ReIDAgent:

    def __init__(
        self,
        model_name="facebook/dinov2-base",
        device=None
    ):

        self.model_name = model_name

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        print("Loading DINOv2 model...")
        print("Model:", model_name)
        print("Device:", self.device)

        self.processor = AutoImageProcessor.from_pretrained(
            model_name
        )

        self.model = AutoModel.from_pretrained(
            model_name
        )

        self.model.to(self.device)
        self.model.eval()

        self.embedding_dimension = (
            self.model.config.hidden_size
        )

        print("DINOv2 loaded successfully.")
        print(
            "Embedding dimension:",
            self.embedding_dimension
        )

    def extract_embedding(self, image):

        if image is None:
            return None

        if not isinstance(image, np.ndarray):
            return None

        if image.size == 0:
            return None

        if len(image.shape) != 3:
            return None

        # OpenCV BGR to RGB
        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb_image)

        inputs = self.processor(
            images=pil_image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.model(**inputs)

            # CLS token embedding
            embedding = outputs.last_hidden_state[:, 0]

            # L2 normalization
            embedding = torch.nn.functional.normalize(
                embedding,
                p=2,
                dim=1
            )

        return embedding[0].cpu().numpy().astype(
            np.float32
        )

    def extract_from_bbox(
        self,
        frame,
        bbox,
        padding=0.05
    ):

        if frame is None or bbox is None:
            return None

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = map(float, bbox)

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 1 or box_height <= 1:
            return None

        pad_x = box_width * padding
        pad_y = box_height * padding

        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))

        x2 = min(width, int(x2 + pad_x))
        y2 = min(height, int(y2 + pad_y))

        if x2 <= x1 or y2 <= y1:
            return None

        animal_crop = frame[y1:y2, x1:x2]

        if animal_crop.size == 0:
            return None

        return self.extract_embedding(animal_crop)

    @staticmethod
    def cosine_similarity(
        embedding_a,
        embedding_b
    ):

        if embedding_a is None or embedding_b is None:
            return 0.0

        embedding_a = np.asarray(
            embedding_a,
            dtype=np.float32
        )

        embedding_b = np.asarray(
            embedding_b,
            dtype=np.float32
        )

        if embedding_a.shape != embedding_b.shape:
            return 0.0

        denominator = (
            np.linalg.norm(embedding_a)
            * np.linalg.norm(embedding_b)
        )

        if denominator == 0:
            return 0.0

        similarity = np.dot(
            embedding_a,
            embedding_b
        ) / denominator

        return float(similarity)
