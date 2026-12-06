"""Reproduce the pooling comparison using generated, explicitly synthetic clips.

This exercise uses average pixel brightness as a stand-in score. It trains no
detector and establishes no real-video detection accuracy. It proves decoding,
pooling arithmetic, validation-only selection and test-source separation.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.uploads import score_video
from app.video import pool_scores
from scripts.evaluate_video import main as evaluate


class BrightnessFixture:
    def scores(self, images):
        import numpy as np
        return [float(np.asarray(image).mean() / 255) for image in images]


def create_clip(path, brightness):
    import cv2
    import numpy as np
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    if not writer.isOpened():
        raise RuntimeError("Cannot create the generated MJPG fixture")
    try:
        for value in brightness:
            for _ in range(10):
                writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "video_scoring_fixture")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    fixtures = output / "generated_clips"
    fixtures.mkdir(parents=True, exist_ok=True)
    # Labels are deliberately constructed fixture classes, not authentic/fake labels.
    specifications = [
        ("val-dark", "val", 0, [10, 230]),
        ("val-bright", "val", 1, [210, 240]),
        ("test-dark", "test", 0, [20, 220]),
        ("test-bright", "test", 1, [190, 240]),
    ]
    rows, checks = [], []
    for identity, split, label, brightness in specifications:
        path = fixtures / f"{identity}.avi"
        create_clip(path, brightness)
        scores, duration = score_video(path.read_bytes(), BrightnessFixture())
        mean = pool_scores(scores, "mean", 1)
        topk = pool_scores(scores, "topk", 1)
        assert len(scores) == 2 and duration == 2
        assert abs(mean - sum(scores) / len(scores)) < 1e-12
        assert abs(topk - max(scores)) < 1e-12
        assert topk > mean  # Nonconstant scores exercise the two distinct methods.
        rows.extend({
            "video_id": identity, "source_video": identity, "label": label,
            "split": split, "frame": frame, "p_fake": score,
        } for frame, score in enumerate(scores))
        checks.append({"video_id": identity, "frame_scores": scores, "mean": mean, "topk_1": topk})
    manifest = output / "synthetic_frame_scores.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    model_id = "synthetic_average_pixel_brightness_not_a_detector"
    evaluate(["--manifest", str(manifest), "--split", "val", "--select", "--top-k", "1",
              "--score-model-id", model_id, "--results-dir", str(output / "validation")])
    selection = output / "validation" / "selection.json"
    evaluate(["--manifest", str(manifest), "--split", "test", "--selection", str(selection),
              "--score-model-id", model_id, "--results-dir", str(output / "test")])
    evidence = {
        "result_kind": "synthetic_software_exercise_not_video_detection_accuracy",
        "score_source": model_id, "passed": True,
        "checks": checks, "selected_on_validation": json.loads(selection.read_text()),
        "note": "Clip labels and scores are constructed to exercise code, not describe real or generated media.",
    }
    (output / "exercise.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Synthetic video-scoring exercise passed: {output / 'exercise.json'}")


if __name__ == "__main__":
    main()
