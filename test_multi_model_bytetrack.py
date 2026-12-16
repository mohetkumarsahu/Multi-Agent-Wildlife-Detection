
from pprint import pprint

from app.agents.tracking_agent import ByteTrackAgent


agent = ByteTrackAgent(
    confidence=0.70,
    image_size=640
)

VIDEO_PATH = "data/wolftest.mp4"

result = agent.track_video(VIDEO_PATH)

print("\n========== MULTI-MODEL BYTETRACK RESULTS ==========")

print("\nVIDEO SUMMARY")
pprint(result["video_info"])

print("\nSPECIES SUMMARY")
pprint(result["summary"])

print("\nANIMAL TRACKS")
pprint(result["tracks"])

print("\nOUTPUT VIDEO")
print(result["output_video"])
