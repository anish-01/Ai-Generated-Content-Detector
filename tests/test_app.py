"""API-contract and inference tests; no trained checkpoints or downloads needed.

The small ASGI client below exercises routing, multipart parsing and responses
without requiring an extra HTTP client dependency or an open network port.
"""

import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from app.main import create_app
from app.predictor import Predictor, PredictorUnavailable


def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), "green").save(buffer, "PNG")
    return buffer.getvalue()


def video_bytes(seconds=2):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
        if not writer.isOpened():
            raise RuntimeError("OpenCV MJPG writer unavailable")
        for index in range(seconds * 10):
            writer.write(np.full((32, 32, 3), index * 3 % 255, dtype=np.uint8))
        writer.release()
        return path.read_bytes()


class AppTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.predictor = Predictor("demo")
        self.app = create_app(self.predictor)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()

    async def asyncTearDown(self):
        await self.lifespan.__aexit__(None, None, None)

    async def request(self, path, contents=None, filename="test.png", field="file"):
        parsed = urlsplit(path)
        headers = []
        body = b""
        if contents is not None:
            boundary = "detector-test-boundary"
            body = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
                f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'
            ).encode() + contents + f"\r\n--{boundary}--\r\n".encode()
            headers = [(b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
                       (b"content-length", str(len(body)).encode())]
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST" if contents is not None else "GET",
            "scheme": "http", "path": parsed.path, "raw_path": parsed.path.encode(),
            "query_string": parsed.query.encode(), "root_path": "", "headers": headers,
            "client": ("127.0.0.1", 1234), "server": ("testserver", 80),
        }
        messages = []
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Event().wait()

        async def send(message):
            messages.append(message)

        await self.app(scope, receive, send)
        code = next(message["status"] for message in messages if message["type"] == "http.response.start")
        response = b"".join(message.get("body", b"") for message in messages)
        return code, response

    async def test_home_and_assets(self):
        for path, expected in [("/", b"upload-form"), ("/static/app.js", b"FormData"),
                               ("/static/styles.css", b"@media")]:
            code, body = await self.request(path)
            self.assertEqual(code, 200)
            self.assertIn(expected, body)

    async def test_health_explicitly_marks_demo(self):
        code, body = await self.request("/health")
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)["is_placeholder"])

    async def test_valid_image_is_demo_not_a_model_result(self):
        code, body = await self.request("/predict", image_bytes())
        data = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(data["probability"], .75)
        self.assertTrue(data["is_placeholder"])
        self.assertIn("not proof", data["disclaimer"])

    async def test_real_label_still_returns_fake_probability(self):
        self.predictor.kind = "resnet50"
        with patch.object(self.predictor, "scores", return_value=[.2]):
            code, body = await self.request("/predict", image_bytes())
        data = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(data["label"], "real")
        self.assertEqual(data["probability"], .2)
        self.assertFalse(data["is_placeholder"])

    async def test_empty_and_disguised_file_rejected(self):
        for contents in (b"", b"text pretending to be an image"):
            code, _ = await self.request("/predict", contents)
            self.assertEqual(code, 400)

    async def test_truncated_image_rejected(self):
        code, _ = await self.request("/predict", image_bytes()[:35])
        self.assertEqual(code, 400)

    async def test_wrong_form_field_rejected(self):
        code, _ = await self.request("/predict", image_bytes(), field="wrong")
        self.assertEqual(code, 422)

    async def test_oversize_upload_rejected(self):
        with patch("app.main.MAX_IMAGE_BYTES", 10):
            code, _ = await self.request("/predict", image_bytes())
        self.assertEqual(code, 413)

    async def test_pixel_limit_rejected(self):
        with patch("app.uploads.MAX_PIXELS", 10):
            code, _ = await self.request("/predict", image_bytes())
        self.assertEqual(code, 413)

    async def test_unavailable_model_never_falls_back(self):
        self.predictor.ready = False
        self.predictor.status_message = "Checkpoint missing"
        code, body = await self.request("/predict", image_bytes())
        self.assertEqual(code, 503)
        self.assertNotIn(b"probability", body)
        _, body = await self.request("/health")
        self.assertFalse(json.loads(body)["ready"])

    async def test_actual_short_video_upload(self):
        code, body = await self.request("/predict/video", video_bytes(), filename="clip.avi")
        data = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(data["sampled_frames"], 2)
        self.assertEqual(data["duration_seconds"], 2)
        self.assertEqual(data["probability"], .75)
        self.assertTrue(data["is_placeholder"])
        self.assertIn("not validated", data["video_warning"])

    async def test_pooling_uses_frame_scores(self):
        for pooling, expected in [("mean", .5), ("topk&top_k=1", .9), ("topk&top_k=30", .5)]:
            with patch("app.main.score_video", return_value=([.1, .9], 2)):
                code, body = await self.request(f"/predict/video?pooling={pooling}", b"video")
            self.assertEqual(code, 200)
            self.assertAlmostEqual(json.loads(body)["probability"], expected)

    async def test_invalid_video_rejected(self):
        code, _ = await self.request("/predict/video", b"not video", filename="clip.mp4")
        self.assertEqual(code, 400)

    async def test_long_video_rejected(self):
        with patch("app.uploads.MAX_VIDEO_SECONDS", 1):
            code, _ = await self.request("/predict/video", video_bytes())
        self.assertEqual(code, 413)

    async def test_invalid_pooling_rejected(self):
        for query in ("pooling=wrong", "top_k=0", "top_k=31"):
            code, _ = await self.request(f"/predict/video?{query}", b"video")
            self.assertEqual(code, 422)


class PredictorTests(unittest.TestCase):
    def test_missing_checkpoint_is_not_demo(self):
        predictor = Predictor("clip_linear", checkpoint="/definitely-missing-detector.pth")
        with self.assertRaises(PredictorUnavailable):
            predictor.load()
        self.assertFalse(predictor.ready)
        self.assertNotEqual(predictor.kind, "demo")

    def test_invalid_model_is_not_demo(self):
        with self.assertRaises(PredictorUnavailable):
            Predictor("unknown").load()

    def test_inference_uses_fake_logit_and_disables_gradients(self):
        import torch

        class TinyModel(torch.nn.Module):
            def forward(self, batch):
                self.grad_enabled = torch.is_grad_enabled()
                return torch.tensor([[0., 2.]]).repeat(len(batch), 1)

        predictor = Predictor("resnet50")
        predictor.model = TinyModel()
        predictor.device = torch.device("cpu")
        predictor.transform = lambda image: torch.zeros(3, 8, 8)
        predictor.ready = True
        scores = predictor.scores([Image.new("RGB", (8, 8))] * 5)
        self.assertEqual(len(scores), 5)
        self.assertAlmostEqual(scores[0], .880797, places=5)
        self.assertFalse(predictor.model.grad_enabled)


if __name__ == "__main__":
    unittest.main()
