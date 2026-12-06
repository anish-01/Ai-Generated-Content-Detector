"""Turn actual browser screenshots into a captioned, silent MP4 demo asset.

Input JSON needs mode=demo or mode=real_model and frames containing image,
caption and seconds. Real-model mode also requires a passing app E2E evidence
file. The resulting silent asset is not the narrated team presentation.
"""

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args(argv)
    try:
        import cv2
        import numpy as np

        data = json.loads(args.manifest.read_text())
        if data.get("mode") not in {"demo", "real_model"}:
            raise ValueError("Manifest mode must explicitly be demo or real_model")
        if not 1 <= args.fps <= 60 or args.output.suffix.lower() != ".mp4":
            raise ValueError("Use an MP4 output and an fps value between 1 and 60")
        frames = data.get("frames", [])
        if not frames:
            raise ValueError("Supply at least one actual screenshot in frames")
        checkpoint = None
        if data["mode"] == "real_model":
            if not data.get("evidence_file"):
                raise ValueError("real_model mode requires evidence_file from verify_app_e2e.py")
            evidence = json.loads((args.manifest.parent / data["evidence_file"]).read_text())
            if evidence.get("passed") is not True or evidence.get("health", {}).get("is_placeholder") is not False:
                raise ValueError("Real-model evidence did not pass or uses a placeholder")
            checkpoint = evidence.get("checkpoint_sha256")
            if not checkpoint:
                raise ValueError("Real-model evidence has no checkpoint identity")
        prepared = []
        for frame in frames:
            path = args.manifest.parent / frame["image"]
            screenshot = cv2.imread(str(path))
            if screenshot is None:
                raise ValueError(f"Cannot read screenshot: {path}")
            seconds = float(frame.get("seconds", 5))
            if not math.isfinite(seconds) or not 0 < seconds <= 120:
                raise ValueError("Each screenshot duration must be more than 0 and at most 120 seconds")
            caption = str(frame.get("caption", ""))
            if not caption.strip():
                raise ValueError("Every screenshot needs an explanatory caption")
            if len(caption) > 220:
                raise ValueError("Keep screenshot captions at 220 characters or fewer")
            prepared.append((path.name, screenshot, seconds, caption))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        candidate = args.output.with_name(args.output.stem + ".partial.mp4")
        writer = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1280, 720))
        if not writer.isOpened():
            raise ValueError("OpenCV cannot create an MP4 video on this machine")
        count = 0
        try:
            for index, (_, screenshot, seconds, caption) in enumerate(prepared, 1):
                canvas = np.full((720, 1280, 3), (239, 245, 244), dtype=np.uint8)
                scale = min(1240 / screenshot.shape[1], 548 / screenshot.shape[0])
                width, height = max(1, round(screenshot.shape[1] * scale)), max(1, round(screenshot.shape[0] * scale))
                resized = cv2.resize(screenshot, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                x, y = (1280 - width) // 2, 54 + (548 - height) // 2
                canvas[y:y + height, x:x + width] = resized
                cv2.rectangle(canvas, (0, 0), (1280, 43), (45, 70, 30), -1)
                banner = "DEMO MODE: fixed placeholder scores" if data["mode"] == "demo" else "TRAINED MODEL: screenshot walkthrough"
                cv2.putText(canvas, banner, (28, 29), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (0, 615), (1280, 720), (45, 70, 30), -1)
                lines = textwrap.wrap(f"{index}/{len(prepared)}. {caption}", width=100)
                for line_number, line in enumerate(lines[:3]):
                    line = line.encode("ascii", errors="replace").decode()
                    cv2.putText(canvas, line, (28, 647 + line_number * 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
                repeats = max(1, round(seconds * args.fps))
                for _ in range(repeats):
                    writer.write(canvas)
                count += repeats
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(candidate))
        try:
            if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
                raise ValueError("The generated demo video could not be verified")
        finally:
            capture.release()
        candidate.replace(args.output)
        evidence = {
            "asset_kind": "captioned_screenshot_demo_only", "silent": True,
            "mode": data["mode"], "checkpoint_sha256": checkpoint,
            "duration_seconds": count / args.fps, "frames": count,
            "screenshots": [item[0] for item in prepared],
            "human_review": "Check screenshot content against its captions. Add actual narration when integrating into the team presentation.",
        }
        args.output.with_suffix(".verification.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence, indent=2))
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"Demo rendering blocked: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
