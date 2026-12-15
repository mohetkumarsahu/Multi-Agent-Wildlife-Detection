
import uuid

from pathlib import Path
from app.config import UPLOAD_DIR
from fastapi import FastAPI, UploadFile, File, HTTPException

from app.orchestration.graph import wildlife_graph


app = FastAPI(
    title="Multi-Agent Wildlife Intelligence System",
    description="AI-powered wildlife detection and monitoring",
    version="1.0.0"
)


UPLOAD_DIR = Path("data/uploads")

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)


@app.get("/")
def home():

    return {
        "project": "Multi-Agent Wildlife Intelligence System",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.post("/api/v1/analyze/image")
async def analyze_image(
    file: UploadFile = File(...)
):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    workflow_id = str(uuid.uuid4())

    extension = Path(file.filename or "").suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid image extension."
        )

    image_path = UPLOAD_DIR / (
        workflow_id + extension
    )

    try:

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Empty image."
            )

        if len(contents) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds 15 MB limit."
            )

        image_path.write_bytes(contents)

        initial_state = {
            "workflow_id": workflow_id,
            "image_path": str(image_path),
            "execution_status": "started",
            "agents_executed": [],
            "errors": [],
            "detections": []
        }

        result = wildlife_graph.invoke(
            initial_state
        )

        if result.get("execution_status") == "failed":
            raise HTTPException(
                status_code=422,
                detail=result.get("errors", ["Analysis failed"])
            )

        return {
            "workflow_id": workflow_id,
            "status": result.get("execution_status"),
            "report": result.get("final_report")
        }

    finally:
        await file.close()


@app.post("/api/v1/analyze/video")
async def analyze_video(
    file: UploadFile = File(...)
):

    allowed_types = [
        "video/mp4",
        "video/avi",
        "video/quicktime",
        "video/x-msvideo"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    workflow_id = str(uuid.uuid4())

    extension = Path(file.filename or "").suffix.lower()

    if extension not in [".mp4", ".avi", ".mov"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid video extension."
        )

    video_path = UPLOAD_DIR / (
        workflow_id + extension
    )

    try:

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Empty video."
            )

        if len(contents) > 200 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Video exceeds 200 MB limit."
            )

        video_path.write_bytes(contents)

        initial_state = {
            "workflow_id": workflow_id,
            "video_path": str(video_path),
            "input_type": "video",
            "execution_status": "started",
            "agents_executed": [],
            "errors": [],
            "detections": [],
            "tracks": []
        }

        result = wildlife_graph.invoke(
            initial_state
        )

        if result.get("execution_status") == "failed":
            raise HTTPException(
                status_code=422,
                detail=result.get("errors")
            )

        return {
            "workflow_id": workflow_id,
            "status": result.get("execution_status"),
            "report": result.get("final_report")
        }

    finally:
        await file.close()
