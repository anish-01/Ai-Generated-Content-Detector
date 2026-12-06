"""Verify real-checkpoint image/video HTTP results against direct inference.

Uses existing images to build a labelled-as-synthetic two-second video fixture.
This validates application plumbing, not video detection accuracy.

python scripts/verify_app_e2e.py --checkpoint checkpoints/resnet50_best.pth \
    --image data/cifake/test/REAL/0000.jpg --output results/app_e2e.json
"""

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import Predictor
from app.uploads import decode_image, score_video
from app.video import pool_scores


def request_json(url, contents=None, filename="fixture.png", timeout=180):
    headers = {}
    if contents is not None:
        boundary = "detector-e2e-verified-upload"
        contents = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n'
        ).encode() + contents + f"\r\n--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    request = urllib.request.Request(url, data=contents, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def create_video(images, path):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (256, 256))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the synthetic AVI fixture")
    try:
        for index in range(20):
            image = images[(index // 10) % len(images)].resize((256, 256))
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            writer.write(np.roll(frame, index % 4, axis=1))
    finally:
        writer.release()


def assert_prediction(data, expected, digest):
    if data.get("is_placeholder") is not False:
        raise AssertionError("Expected a real trained-model response, not a placeholder")
    if data.get("checkpoint_sha256") != digest:
        raise AssertionError("HTTP server and direct inference use different checkpoints")
    if not math.isclose(data["probability"], expected, rel_tol=1e-5, abs_tol=1e-5):
        raise AssertionError(f"HTTP score {data['probability']} does not match direct score {expected}")
    if data["label"] != ("ai_generated" if expected >= .5 else "real"):
        raise AssertionError("Response label does not agree with P(fake)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model", choices=["resnet50", "clip_linear"], default="resnet50")
    parser.add_argument("--image", action="append", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="CPU avoids competing with concurrent GPU training")
    parser.add_argument("--base-url", help="Use an already-running server instead of starting a temporary one")
    parser.add_argument("--port", type=int, default=0, help="0 chooses an available localhost port")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "app_e2e.json")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    import torch
    torch.set_num_threads(args.cpu_threads)
    checkpoint = args.checkpoint.resolve()
    direct = Predictor(args.model, checkpoint, args.device)
    direct.load()
    digest = direct.checkpoint_sha256
    images = [decode_image(path.read_bytes()) for path in args.image]
    process = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    server_log = args.output.with_suffix(".server.log")
    log = None
    if not args.base_url and args.port == 0:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            args.port = reservation.getsockname()[1]
    base = args.base_url.rstrip("/") if args.base_url else f"http://127.0.0.1:{args.port}"
    try:
        if not args.base_url:
            env = dict(os.environ, DETECTOR_MODEL=args.model, DETECTOR_CHECKPOINT=str(checkpoint),
                       DETECTOR_DEVICE=args.device, PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS=str(args.cpu_threads), MKL_NUM_THREADS=str(args.cpu_threads))
            log = server_log.open("w")
            process = subprocess.Popen([
                sys.executable, "-B", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                "--port", str(args.port),
            ], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 240
        while True:
            if process and process.poll() is not None:
                raise RuntimeError(f"Temporary server exited; inspect {server_log}")
            try:
                status, health = request_json(base + "/health", timeout=1)
                if status == 200:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Detector server did not become available")
            time.sleep(.25)
        if not health["ready"] or health["is_placeholder"]:
            raise AssertionError("Real checkpoint failed to load in the HTTP server")
        results = {"model": args.model, "checkpoint_sha256": digest, "health": health, "images": []}
        for path, image in zip(args.image, images):
            expected = direct.scores([image])[0]
            status, data = request_json(base + "/predict", path.read_bytes(), "fixture.png")
            if status != 200:
                raise AssertionError(f"Image upload failed: {status}: {data}")
            assert_prediction(data, expected, digest)
            results["images"].append({"path": str(path), "direct_probability": expected, "http": data})
        with tempfile.TemporaryDirectory(prefix="detector-e2e-") as directory:
            path = Path(directory) / "synthetic_fixture.avi"
            create_video(images, path)
            contents = path.read_bytes()
            frame_scores, duration = score_video(contents, direct)
            results["video"] = {
                "fixture_kind": "synthetic motion from input images, not a video accuracy benchmark",
                "duration_seconds": duration, "frame_scores": frame_scores, "pooling": {},
            }
            for method in ("mean", "topk"):
                status, data = request_json(base + f"/predict/video?pooling={method}&top_k=1", contents, "fixture.avi")
                if status != 200:
                    raise AssertionError(f"Video upload failed: {status}: {data}")
                expected = pool_scores(frame_scores, method, 1)
                assert_prediction(data, expected, digest)
                if data["sampled_frames"] != len(frame_scores):
                    raise AssertionError("API and direct video sampling disagree")
                results["video"]["pooling"][method] = data
        errors = {}
        for name, contents, expected in [("empty", b"", 400), ("invalid", b"not an image", 400)]:
            status, data = request_json(base + "/predict", contents)
            if status != expected:
                raise AssertionError(f"Expected {expected} for {name}; got {status}")
            errors[name] = {"status": status, "response": data}
        results["error_checks"] = errors
        results["passed"] = True
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps({"passed": True, "model": args.model, "checkpoint_sha256": digest,
                          "images": len(images), "video_methods": ["mean", "topk"],
                          "evidence": str(args.output)}, indent=2))
    finally:
        if process:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if log:
            log.close()


if __name__ == "__main__":
    main()
