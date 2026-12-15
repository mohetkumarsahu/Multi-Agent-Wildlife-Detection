
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


class DINOv2ReIDAgent:

    def __init__(
        self,
        similarity_threshold=0.85,
        max_embeddings_per_animal=10,
        device=None,
        registry_path=None
    ):
        self.similarity_threshold = similarity_threshold
        self.max_embeddings_per_animal = max_embeddings_per_animal

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.base_dir = Path(__file__).resolve().parents[2]
        self.registry_dir = self.base_dir / "data" / "registry"
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        if registry_path is None:
            self.registry_path = (
                self.registry_dir / "animal_registry.json"
            )
        else:
            custom_path = Path(registry_path)

            if not custom_path.is_absolute():
                custom_path = self.base_dir / custom_path

            self.registry_path = custom_path.resolve()
            self.registry_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

        print("Loading DINOv2 Re-ID model...")

        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitb14",
            trust_repo=True,
            skip_validation=True
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((518, 518)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        ])

        self.registry = self._load_registry()

        print("DINOv2 Re-ID model loaded successfully.")
        print("Device:", self.device)
        print("Registry:", self.registry_path)
        print("Registered animals:", len(
            self.registry["animals"]
        ))

    # --------------------------------------------------
    # REGISTRY
    # --------------------------------------------------

    def _load_registry(self):

        if not self.registry_path.exists():
            return {
                "version": 1,
                "animals": {}
            }

        try:
            with open(
                self.registry_path,
                "r",
                encoding="utf-8"
            ) as file:
                registry = json.load(file)

            if not isinstance(registry, dict):
                raise ValueError("Invalid registry format.")

            registry.setdefault("version", 1)
            registry.setdefault("animals", {})

            animals = registry["animals"]

            if not isinstance(animals, (list, dict)):
                raise ValueError(
                    "'animals' must be a list or dictionary."
                )

            return registry

        except (json.JSONDecodeError, OSError, ValueError) as error:
            raise RuntimeError(
                f"Could not load registry: {self.registry_path}"
            ) from error

    def _save_registry(self):

        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_path = self.registry_path.with_suffix(
            self.registry_path.suffix + ".tmp"
        )

        try:
            with open(
                temp_path,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    self.registry,
                    file,
                    indent=4
                )

            os.replace(temp_path, self.registry_path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

    def save(self):
        self._save_registry()

    # --------------------------------------------------
    # REGISTRY FORMAT COMPATIBILITY
    # --------------------------------------------------

    def _iter_animals(self):
        """
        Return (animal_id, animal_data) pairs
        for either list-based or dictionary-based registries.
        """

        animals = self.registry.get("animals", {})

        if isinstance(animals, list):

            for animal_data in animals:

                if not isinstance(animal_data, dict):
                    continue

                animal_id = animal_data.get("animal_id")

                if animal_id:
                    yield str(animal_id), animal_data

        elif isinstance(animals, dict):

            for animal_id, animal_data in animals.items():

                if not isinstance(animal_data, dict):
                    continue

                yield str(animal_id), animal_data

    def _get_animal(self, animal_id):

        animals = self.registry["animals"]
        animal_id = str(animal_id)

        if isinstance(animals, dict):
            return animals.get(animal_id)

        if isinstance(animals, list):

            for animal_data in animals:

                if (
                    isinstance(animal_data, dict)
                    and str(animal_data.get("animal_id")) == animal_id
                ):
                    return animal_data

        return None

    def _store_animal(self, animal_id, animal_data):

        animals = self.registry["animals"]
        animal_id = str(animal_id)

        if isinstance(animals, dict):
            animals[animal_id] = animal_data
            return

        if isinstance(animals, list):
            animals.append(animal_data)
            return

        raise ValueError("Unsupported registry storage format.")

    # --------------------------------------------------
    # SPECIES ID PREFIX
    # --------------------------------------------------

    def _get_species_prefix(self, species):

        prefixes = {
            "elephant": "ELE",
            "buffalo": "BUF",
            "rhino": "RHI",
            "zebra": "ZEB",
            "leopard": "LEP",
            "wolf": "WOL"
        }

        return prefixes.get(
            str(species).lower(),
            str(species).upper()[:3]
        )

    def _next_animal_id(self, species):

        prefix = self._get_species_prefix(species)

        existing_ids = [
            animal_id
            for animal_id, _ in self._iter_animals()
        ]

        numbers = []

        for animal_id in existing_ids:

            if not animal_id.startswith(prefix + "-"):
                continue

            try:
                numbers.append(
                    int(animal_id.split("-")[-1])
                )
            except ValueError:
                continue

        next_number = max(numbers, default=0) + 1

        return f"{prefix}-{next_number:06d}"

    # --------------------------------------------------
    # EMBEDDING EXTRACTION
    # --------------------------------------------------

    @torch.inference_mode()
    def extract_embedding(self, image):

        if image is None:
            return None

        try:
            if isinstance(image, np.ndarray):

                if image.size == 0:
                    return None

                image = Image.fromarray(
                    image[:, :, ::-1]
                )

            elif not isinstance(image, Image.Image):
                return None

            image = image.convert("RGB")

            tensor = self.transform(image)
            tensor = tensor.unsqueeze(0).to(self.device)

            features = self.model.forward_features(tensor)

            embedding = features["x_norm_clstoken"]

            embedding = F.normalize(
                embedding,
                p=2,
                dim=1
            )

            return embedding.squeeze(0).cpu().numpy().astype(
                np.float32
            )

        except Exception as error:
            print("Embedding extraction failed:", error)
            return None

    def extract_from_bbox(self, frame, bbox):

        if frame is None or bbox is None:
            return None

        try:
            x1, y1, x2, y2 = map(int, bbox)

            height, width = frame.shape[:2]

            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                return None

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                return None

            return self.extract_embedding(crop)

        except Exception as error:
            print("BBox embedding extraction failed:", error)
            return None

    # --------------------------------------------------
    # SIMILARITY
    # --------------------------------------------------

    def cosine_similarity(self, embedding1, embedding2):

        if embedding1 is None or embedding2 is None:
            return 0.0

        try:
            embedding1 = np.asarray(
                embedding1,
                dtype=np.float32
            ).reshape(-1)

            embedding2 = np.asarray(
                embedding2,
                dtype=np.float32
            ).reshape(-1)

            if embedding1.shape != embedding2.shape:
                return 0.0

            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)

            if norm1 <= 1e-12 or norm2 <= 1e-12:
                return 0.0

            similarity = np.dot(
                embedding1,
                embedding2
            ) / (norm1 * norm2)

            return float(
                np.clip(similarity, -1.0, 1.0)
            )

        except (ValueError, TypeError, FloatingPointError):
            return 0.0

    # --------------------------------------------------
    # IDENTITY MATCHING
    # --------------------------------------------------

    def match_identity(
        self,
        embedding,
        species,
        claimed_ids=None
    ):

        if embedding is None:
            return None, 0.0

        species = str(species).lower()
        claimed_ids = set(claimed_ids or [])

        best_animal_id = None
        best_similarity = -1.0

        for animal_id, animal_data in self._iter_animals():

            if animal_id in claimed_ids:
                continue

            registered_species = str(
                animal_data.get("species", "")
            ).lower()

            if registered_species != species:
                continue

            stored_embeddings = animal_data.get(
                "embeddings",
                []
            )

            if not isinstance(stored_embeddings, list):
                continue

            for stored_embedding in stored_embeddings:

                similarity = self.cosine_similarity(
                    embedding,
                    stored_embedding
                )

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_animal_id = animal_id

        if (
            best_animal_id is not None
            and best_similarity >= self.similarity_threshold
        ):
            return best_animal_id, float(best_similarity)

        return None, max(float(best_similarity), 0.0)

    # --------------------------------------------------
    # REGISTRY UPDATE
    # --------------------------------------------------

    def update_registry(
        self,
        animal_id,
        embedding,
        metadata=None
    ):

        if embedding is None:
            return False

        animal_data = self._get_animal(animal_id)

        if animal_data is None:
            return False

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(-1)

        norm = np.linalg.norm(embedding)

        if not np.isfinite(norm) or norm <= 1e-12:
            return False

        embedding = (embedding / norm).tolist()

        animal_data.setdefault("embeddings", [])

        if not isinstance(animal_data["embeddings"], list):
            return False

        animal_data["embeddings"].append(embedding)

        if (
            self.max_embeddings_per_animal > 0
            and len(animal_data["embeddings"])
            > self.max_embeddings_per_animal
        ):
            animal_data["embeddings"] = (
                animal_data["embeddings"][
                    -self.max_embeddings_per_animal:
                ]
            )

        animal_data["embedding_count"] = len(
            animal_data["embeddings"]
        )

        if metadata:
            animal_data.setdefault("metadata", {})
            animal_data["metadata"].update(metadata)

        return True

    # --------------------------------------------------
    # CREATE IDENTITY
    # --------------------------------------------------

    def create_identity(
        self,
        embedding,
        species,
        metadata=None
    ):

        if embedding is None:
            return None

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(-1)

        norm = np.linalg.norm(embedding)

        if not np.isfinite(norm) or norm <= 1e-12:
            return None

        embedding = (embedding / norm).tolist()

        animal_id = self._next_animal_id(species)

        animal_data = {
            "animal_id": animal_id,
            "species": str(species).lower(),
            "embeddings": [embedding],
            "embedding_count": 1,
            "metadata": metadata or {}
        }

        self._store_animal(animal_id, animal_data)

        return animal_id

    # --------------------------------------------------
    # ASSIGN IDENTITY
    # --------------------------------------------------

    def assign_identity(
        self,
        embedding,
        species,
        metadata=None,
        claimed_ids=None
    ):

        if embedding is None:
            return None, 0.0, False

        matched_id, similarity = self.match_identity(
            embedding=embedding,
            species=species,
            claimed_ids=claimed_ids
        )

        if matched_id is not None:

            self.update_registry(
                animal_id=matched_id,
                embedding=embedding,
                metadata=metadata
            )

            return matched_id, similarity, True

        new_id = self.create_identity(
            embedding=embedding,
            species=species,
            metadata=metadata
        )

        return new_id, similarity, False

    # --------------------------------------------------
    # REGISTRY SUMMARY
    # --------------------------------------------------

    def get_registry_summary(self):

        species_counts = {}

        animals = list(self._iter_animals())

        for _, animal_data in animals:

            species = animal_data.get(
                "species",
                "unknown"
            )

            species_counts[species] = (
                species_counts.get(species, 0) + 1
            )

        return {
            "total_animals": len(animals),
            "species_counts": species_counts,
            "registry_path": str(self.registry_path)
        }
