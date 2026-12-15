
from typing import List
from pydantic import BaseModel, Field


class AnimalObservation(BaseModel):
    species: str = Field(description="Likely animal species")
    confidence: str = Field(
        description="Qualitative confidence: high, medium, or low"
    )
    visible_features: List[str] = Field(default_factory=list)
    visible_activity: str = Field(
        description="Activity visibly supported by the image"
    )


class EnvironmentObservation(BaseModel):
    habitat: str = "unknown"
    terrain: str = "unknown"
    weather_visibility: str = "unknown"
    human_presence: bool = False


class VisionAssessment(BaseModel):
    scene_summary: str
    animals: List[AnimalObservation] = Field(default_factory=list)
    environment: EnvironmentObservation
    possible_risks: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
