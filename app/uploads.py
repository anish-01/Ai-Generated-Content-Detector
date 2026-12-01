"""Decode uploads using their contents, with bounded image/video dimensions."""

import io
import math
import tempfile
import warnings
from pathlib import Path

from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 16_000_000
MAX_VIDEO_SECONDS = 30
MAX_VIDEO_FRAMES = 3_600


def decode_image(contents):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, "Images must contain at most 16 million pixels")
                image.verify()
            with Image.open(io.BytesIO(contents)) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise HTTPException(413, "Image dimensions are too large")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise HTTPException(400, "Upload a valid, decodable image")


def score_video(contents, predictor):
    import cv2

    with tempfile.TemporaryDirectory(prefix="detector-video-") as directory:
        path = Path(directory) / "upload.mp4"
        path.write_bytes(contents)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise HTTPException(400, "Upload a valid MP4, MOV or AVI video")
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(fps) or not 0 < fps <= 120 or not math.isfinite(count) or count <= 0:
                raise HTTPException(400, "Video has invalid duration or frame-rate metadata")
            duration = count / fps
            if duration > MAX_VIDEO_SECONDS or count > MAX_VIDEO_FRAMES:
                raise HTTPException(413, "Videos must be at most 30 seconds and 120 fps")
            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not 0 < width * height <= MAX_PIXELS:
                raise HTTPException(413, "Video frames must contain at most 16 million pixels")
            step = max(1, round(fps))
            scores = []
            decoded = 0
            while capture.grab():
                if decoded >= min(MAX_VIDEO_FRAMES, math.ceil(fps * MAX_VIDEO_SECONDS)):
                    raise HTTPException(413, "Decoded video exceeds the 30-second limit")
                if decoded % step == 0:
                    ok, frame = capture.retrieve()
                    if not ok or frame is None:
                        raise HTTPException(400, "A sampled video frame could not be decoded")
                    if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
                        raise HTTPException(413, "Video frame dimensions are too large")
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    # Score one frame at a time, preserving the image model's
                    # exact preprocessing without retaining an entire clip.
                    scores.append(predictor.scores([image])[0])
                    if len(scores) > 30:
                        raise HTTPException(413, "Video contains too many sampled frames")
                decoded += 1
            if not scores or decoded < max(1, int(count) - 1):
                raise HTTPException(400, "Video is empty, truncated or could not be decoded completely")
            return scores, decoded / fps
        finally:
            capture.release()
