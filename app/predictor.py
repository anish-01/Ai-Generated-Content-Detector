"""Load a detector once and serialize inference on the shared model/device."""

import math
import hashlib
import os
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]


class PredictorUnavailable(RuntimeError):
    pass


class PredictionError(RuntimeError):
    """A loaded model could not produce a valid score for an upload."""


class Predictor:
    def __init__(self, kind="resnet50", checkpoint=None, device="auto"):
        self.kind = kind
        self.checkpoint = Path(checkpoint) if checkpoint else ROOT / "checkpoints" / f"{kind}_best.pth"
        if not self.checkpoint.is_absolute():
            self.checkpoint = ROOT / self.checkpoint
        self.device_name = device
        self.ready = False
        self.status_message = "Detector has not loaded"
        self.lock = Lock()
        self.checkpoint_sha256 = None

    @classmethod
    def from_environment(cls):
        return cls(
            kind=os.getenv("DETECTOR_MODEL", "resnet50"),
            checkpoint=os.getenv("DETECTOR_CHECKPOINT") or None,
            device=os.getenv("DETECTOR_DEVICE", "auto"),
        )

    def load(self):
        try:
            if self.kind == "demo":
                self.ready = True
                self.status_message = "Every valid upload receives a fixed 75% test score"
                return
            if self.kind not in {"resnet50", "clip_linear"}:
                raise ValueError("DETECTOR_MODEL must be clip_linear, resnet50 or demo")
            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"Missing trained checkpoint: {self.checkpoint}")

            import torch
            from models.dataset import get_device, get_transform
            # Reuse the evaluation loaders: they validate architecture, label
            # order and weights, loading checkpoints with weights_only=True.
            from scripts.evaluate_in_distribution import LOADERS, PREPROCESS

            self.device = get_device() if self.device_name == "auto" else torch.device(self.device_name)
            self.model, _ = LOADERS[self.kind](self.checkpoint, self.device)
            self.transform = get_transform(model=PREPROCESS[self.kind], train=False)
            digest = hashlib.sha256()
            with self.checkpoint.open("rb") as checkpoint_file:
                for block in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                    digest.update(block)
            self.checkpoint_sha256 = digest.hexdigest()
            self.ready = True
            self.status_message = "Detector ready"
        except Exception as error:
            self.ready = False
            self.status_message = (
                "The trained detector is unavailable. The project team must install "
                "and load the selected model weights before analysis can run."
            )
            raise PredictorUnavailable(str(error)) from error

    def scores(self, images):
        if not self.ready:
            raise PredictorUnavailable(self.status_message)
        if self.kind == "demo":
            return [0.75] * len(images)

        import torch

        scores = []
        try:
            with self.lock, torch.inference_mode():
                for start in range(0, len(images), 4):
                    batch = torch.stack([self.transform(image) for image in images[start:start + 4]])
                    logits = self.model(batch.to(self.device))
                    if logits.shape != (len(batch), 2):
                        raise PredictionError("Detector must return two logits per image")
                    scores.extend(logits.float().softmax(dim=1)[:, 1].cpu().tolist())
        except Exception as error:
            raise PredictionError(str(error)) from error
        if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
            raise PredictionError("Detector returned an invalid probability")
        return scores
