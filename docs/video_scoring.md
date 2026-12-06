# Video scoring and comparison

The upload API and offline evaluator share `app.video.pool_scores`:

- **Mean:** arithmetic mean of every sampled frame's P(fake).
- **Top-k:** arithmetic mean of the k largest P(fake) values, using every frame
  when the video contains fewer than k samples. The default k is five, fixed
  before looking at test results. Scores must be finite and in [0,1].

Mean asks how much generated-image evidence appears on average. Top-k emphasizes
a short high-scoring segment and can increase false positives from a few unusual
frames. Neither is a calibrated probability that a whole video is manipulated.
The UI identifies both as experimental aggregate frame scores.

The upload path samples approximately one frame per second from clips up to
30 seconds. It uses the same deterministic image preprocessing as the chosen
detector. Video decoding and inference run outside the event loop and the shared
model serializes its own inference calls. Codec support comes from OpenCV.

## Labelled manifest contract

Each CSV row needs `video_id`, `source_video`, `label` (0=real, 1=fake), and
`split` (`train`, `val`, `test`). Use exactly one of these payload forms:

1. `video_path`: one file row per video, relative to the repo root (or `--root`).
2. `frame_path`: one row per already-sampled frame, grouped by `video_id`.
3. `p_fake`: one row per saved frame score, grouped by `video_id`. Supply
   `--score-model-id` with the checkpoint digest or documented model identity.

The frame-extraction CSV's `path`, `generator` and `video` columns are accepted
as alternatives to `frame_path` and `video_id`; add an explicit `split` column.
Use `source_video` to connect original and manipulated versions of a clip. A
source cannot cross split boundaries. Video IDs cannot have contradictory
labels or splits. Both classes are required for ROC-AUC.

Example with already-scored frames:

```csv
video_id,source_video,label,split,p_fake
real-a,a,0,val,0.1
real-a,a,0,val,0.2
fake-b,b,1,val,0.8
fake-b,b,1,val,0.9
```

## Select on validation, evaluate on test

```bash
python scripts/evaluate_video.py --manifest video_val.csv --split val \
  --select --top-k 5 --results-dir results/video_validation

python scripts/evaluate_video.py --manifest video_test.csv --split test \
  --selection results/video_validation/selection.json \
  --results-dir results/video_test
```

For saved frame scores, add the same `--score-model-id` to both commands.
For a custom checkpoint, use `--model resnet50 --checkpoint /path/to/model.pth`.

The validation run freezes the method with the lowest validation log-loss.
`selection.json` records the selected configuration, validation source IDs,
manifest fingerprint and model identity. The test run rejects an overlapping
source or a different checkpoint/model. `--select` on test data is an error.
Each output directory contains per-video `predictions.csv`, `summary.csv`
(accuracy, ROC-AUC and log-loss for each method), and provenance metadata.

This code does not download FaceForensics++ or fabricate benchmark results.
The project has not supplied labelled, independent video validation/test data
in this build environment, so no measured video accuracy is claimed. A generated
test clip only demonstrates that upload, decoding, sampling and aggregation work.

## Reproducible synthetic software exercise

```bash
python scripts/exercise_video_scoring.py
```

This creates four two-second MJPG clips whose frames have different brightness
levels. Average decoded pixel brightness supplies a deliberately synthetic
stand-in score. The exercise checks distinct mean/top-k arithmetic, groups frame
scores by clip, selects on the validation fixture and applies the frozen choice
to separate test-fixture sources. Its outputs live in
`results/video_scoring_fixture/`, with an explicit synthetic marker in
`exercise.json`. These constructed labels and brightness scores do not measure
AI-content or real-video detection accuracy. The app test suite separately
checks that the HTTP endpoint and direct decoder produce identical aggregate
scores from the same varied-score generated clip.
