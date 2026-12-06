"""API-contract and inference tests; no trained checkpoints or downloads needed.

The small ASGI client below exercises routing, multipart parsing and responses
without requiring an extra HTTP client dependency or an open network port.
"""

import asyncio
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from app.main import create_app
from app.predictor import PredictionError, Predictor, PredictorUnavailable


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

    async def test_inference_failure_returns_json_service_error(self):
        with patch.object(self.predictor, "scores", side_effect=PredictionError("simulated backend failure")):
            code, body = await self.request("/predict", image_bytes())
        self.assertEqual(code, 503)
        self.assertIn("could not process", json.loads(body)["detail"])
        self.assertNotIn("simulated backend", body.decode())

    async def test_video_inference_failure_returns_json_service_error(self):
        with patch.object(self.predictor, "scores", side_effect=PredictionError("simulated backend failure")):
            code, body = await self.request("/predict/video", video_bytes())
        self.assertEqual(code, 503)
        self.assertIsInstance(json.loads(body)["detail"], str)

    async def test_home_and_health_respond_while_prediction_is_busy(self):
        entered, release = threading.Event(), threading.Event()

        def slow_scores(images):
            entered.set()
            if not release.wait(3):
                raise AssertionError("Test failed to release the prediction worker")
            return [.75]

        with patch.object(self.predictor, "scores", side_effect=slow_scores):
            pending = asyncio.create_task(self.request("/predict", image_bytes()))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                for endpoint in ("/", "/health"):
                    code, _ = await asyncio.wait_for(self.request(endpoint), timeout=1)
                    self.assertEqual(code, 200)
                self.assertFalse(pending.done())
            finally:
                release.set()
            code, _ = await pending
            self.assertEqual(code, 200)

    async def test_decoded_video_pooling_matches_direct_varied_frame_scores(self):
        from app.uploads import score_video
        from app.video import pool_scores

        def brightness_scores(images):
            return [float(np.asarray(image).mean() / 255) for image in images]

        contents = video_bytes()
        with patch.object(self.predictor, "scores", side_effect=brightness_scores):
            direct_scores, _ = score_video(contents, self.predictor)
            self.assertNotEqual(direct_scores[0], direct_scores[1])
            for pooling in ("mean", "topk"):
                code, body = await self.request(f"/predict/video?pooling={pooling}&top_k=1", contents)
                data = json.loads(body)
                self.assertEqual(code, 200)
                self.assertEqual(data["frame_probabilities"], direct_scores)
                self.assertAlmostEqual(data["probability"], pool_scores(direct_scores, pooling, 1))
                self.assertTrue(data["is_placeholder"])

    async def test_video_frames_are_rgb_and_keep_original_dimensions(self):
        from app.uploads import score_video

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "colors.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (40, 32))
            self.assertTrue(writer.isOpened())
            for bgr in ((0, 0, 240), (240, 0, 0)):
                for _ in range(10):
                    writer.write(np.full((32, 40, 3), bgr, dtype=np.uint8))
            writer.release()
            sizes = []

            def red_score(images):
                sizes.extend(image.size for image in images)
                return [float(np.asarray(image)[:, :, 0].mean() / 255) for image in images]

            with patch.object(self.predictor, "scores", side_effect=red_score):
                scores, _ = score_video(path.read_bytes(), self.predictor)
            self.assertEqual(sizes, [(40, 32), (40, 32)])
            self.assertGreater(scores[0], .8)
            self.assertLess(scores[1], .1)


class PredictorTests(unittest.TestCase):
    def test_default_is_resnet_based_on_current_results(self):
        self.assertEqual(Predictor().kind, "resnet50")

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

    def test_nonfinite_output_is_rejected(self):
        import torch

        class BrokenModel(torch.nn.Module):
            def forward(self, batch):
                return torch.tensor([[float("nan"), 1.]]).repeat(len(batch), 1)

        predictor = Predictor("resnet50")
        predictor.model = BrokenModel()
        predictor.device = torch.device("cpu")
        predictor.transform = lambda image: torch.zeros(3, 8, 8)
        predictor.ready = True
        with self.assertRaises(PredictionError):
            predictor.scores([Image.new("RGB", (8, 8))])

    def test_compact_inference_checkpoint_loads_without_optimizer_state(self):
        import gc
        import hashlib
        import torch
        from models.resnet50 import build_resnet50

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compact.pth"
            model = build_resnet50(pretrained=False)
            torch.save({
                "architecture": "resnet50", "num_classes": 2,
                "label_map": {0: "real", 1: "fake"}, "model_state": model.state_dict(),
            }, path)
            del model
            gc.collect()
            predictor = Predictor("resnet50", path, "cpu")
            predictor.load()
            self.assertTrue(predictor.ready)
            self.assertFalse(predictor.model.training)
            self.assertEqual(predictor.checkpoint_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
            score = predictor.scores([Image.new("RGB", (32, 32))])[0]
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1)


if __name__ == "__main__":
    unittest.main()
