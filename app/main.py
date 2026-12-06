"""Upload API. Run with: python -m uvicorn app.main:app --reload."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.predictor import PredictionError, Predictor, PredictorUnavailable
from app.uploads import decode_image, score_video
from app.video import pool_scores

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
DISCLAIMER = (
    "This is a model estimate, not proof of origin or a calibrated certainty. "
    "Unseen generators, cropping and compression can cause errors. "
    "Do not use this result alone to accuse a creator or decide whether content is authentic."
)


def create_app(predictor=None):
    @asynccontextmanager
    async def lifespan(application):
        service = predictor or Predictor.from_environment()
        application.state.predictor = service
        try:
            await run_in_threadpool(service.load)
        except PredictorUnavailable as error:
            logging.getLogger(__name__).warning("Detector unavailable: %s", error)
        yield

    application = FastAPI(title="AI Content Detector", lifespan=lifespan)
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.exception_handler(PredictionError)
    async def inference_error(request, error):
        from fastapi.responses import JSONResponse
        logging.getLogger(__name__).error("Prediction failed: %s", error)
        return JSONResponse(status_code=503, content={
            "detail": "The detector could not process this upload. Try a smaller file or restart the server."
        })

    @application.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health")
    def health(request: Request):
        service = request.app.state.predictor
        return {
            "ready": service.ready,
            "model": service.kind,
            "checkpoint_sha256": getattr(service, "checkpoint_sha256", None),
            "is_placeholder": service.kind == "demo",
            "message": service.status_message,
            "disclaimer": DISCLAIMER,
        }

    @application.post("/predict")
    def predict(request: Request, file: UploadFile):
        # FastAPI runs synchronous endpoints in its thread pool so decoding and
        # inference do not block the event loop.
        try:
            contents = read_upload(file, MAX_IMAGE_BYTES)
            image = decode_image(contents)
            service = require_predictor(request)
            return result(file.filename, service.scores([image])[0], service, media_type="image")
        finally:
            file.file.close()

    @application.post("/predict/video")
    def predict_video(
        request: Request,
        file: UploadFile,
        pooling: str = Query("mean", pattern="^(mean|topk)$"),
        top_k: int = Query(5, ge=1, le=30),
    ):
        try:
            contents = read_upload(file, MAX_VIDEO_BYTES)
            service = require_predictor(request)
            scores, duration = score_video(contents, service)
            return result(
                file.filename, pool_scores(scores, pooling, top_k), service, media_type="video",
                pooling=pooling, top_k=min(top_k, len(scores)) if pooling == "topk" else None,
                sampled_frames=len(scores), duration_seconds=round(duration, 2),
                frame_probabilities=scores,
                video_warning=(
                    "Experimental aggregation of image-model frame scores; "
                    "not validated on a video benchmark."
                ),
            )
        finally:
            file.file.close()

    return application


def read_upload(file, limit):
    contents = file.file.read(limit + 1)
    if len(contents) > limit:
        raise HTTPException(413, f"Upload exceeds the {limit // (1024 * 1024)} MB limit")
    if not contents:
        raise HTTPException(400, "The uploaded file is empty")
    return contents


def require_predictor(request):
    service = request.app.state.predictor
    if not service.ready:
        raise HTTPException(503, service.status_message)
    return service


def result(filename, score, service, **extra):
    return {
        "filename": filename,
        "label": "ai_generated" if score >= 0.5 else "real",
        "probability": score,  # Always P(fake), even when the label is real.
        "is_placeholder": service.kind == "demo",
        "model": service.kind,
        "checkpoint_sha256": getattr(service, "checkpoint_sha256", None),
        "disclaimer": DISCLAIMER,
        **extra,
    }


app = create_app()
