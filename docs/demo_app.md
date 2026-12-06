# Demo application: running, verification and remaining work

## Run

From the repository root, activate the virtual environment, install
`requirements.txt` if needed, then run:

```bash
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. API docs are at <http://127.0.0.1:8000/docs>.
`/health` reports model readiness.

The default is `resnet50`. The team's recorded checkpoint has higher clean test
accuracy (98.15% versus 95.34%) and higher accuracy on the same 500-image
Midjourney holdout (71.8% versus 64.4%). CLIP is more robust to resizing and
cropping, so both architectures remain selectable. The default does not imply
reliability on arbitrary uploads. If the missing weights are recreated locally,
the new checkpoint needs its own verification and must not inherit the original
checkpoint's benchmark numbers without evaluation.

Place the selected `resnet50_best.pth` in `checkpoints/`, or set an explicit
checkpoint path below. For CLIP, `clip_linear_best.pth` and the frozen encoder
weights must both be available to `open_clip` (its first load may download the
encoder). Restart after installing weights. Do not commit the large weights.

```bash
# Explicit placeholder demo, never represented as real inference:
DETECTOR_MODEL=demo python -m uvicorn app.main:app --reload

# Real CLIP with an optional custom checkpoint:
DETECTOR_MODEL=clip_linear DETECTOR_CHECKPOINT=/path/to/clip_linear_best.pth python -m uvicorn app.main:app --reload

# Real ResNet (the default), if its checkpoint is supplied:
DETECTOR_MODEL=resnet50 python -m uvicorn app.main:app --reload
```

`DETECTOR_DEVICE` accepts `cpu`, `mps`, `cuda` or `auto` (default: CUDA, MPS,
then CPU). Invalid or missing checkpoints produce an unavailable state and 503
prediction responses, never a silent placeholder fallback. Details go to the
server log.

Successful readiness and prediction responses include `checkpoint_sha256`, so a
recording or verification run can identify exactly which weights it used.
Unexpected model inference failures return a JSON 503 response rather than an
HTML traceback or a fabricated prediction.

## API and scoring

- `POST /predict`: multipart `file`; up to 20 MiB and 16 million pixels.
- `POST /predict/video`: multipart `file`; MP4/MOV/AVI, up to 50 MiB, 30 seconds,
  120 fps and 16 million pixels per frame. Codecs depend on OpenCV.
- `pooling=mean`: average all sampled frame probabilities.
- `pooling=topk&top_k=5`: average the five largest frame probabilities, or all
  available scores if fewer than five exist. Valid k: 1–30.
- Both methods use the reusable `app.video.pool_scores` function. The offline
  evaluator and HTTP API share this implementation.
- Sampling is approximately one frame per second (`round(fps)` interval), up
  to 30 frames. Frames are scored one at a time with the image model's exact
  evaluation transform, without keeping the whole clip in memory.
- `probability` always means P(fake), even for a `real` label. Threshold: 0.5.
  These softmax scores are not calibrated certainties on arbitrary uploads.
- Video outputs aggregate image-model scores; they are not validated video probabilities.
- Demo mode always returns 0.75 with `is_placeholder: true`.

Uploads are not intentionally persisted. Multipart parsing can spool to temporary
storage; video decoding uses temporary files removed afterward. Size checks run
after multipart parsing. A public deployment also needs an ingress/proxy body
limit, timeouts and concurrency/resource limits. This is a local research demo.

## Verify

```bash
python -B -m unittest discover -s tests -p test_app.py -v
python -B -m unittest discover -s tests -p test_video.py -v
node --check app/static/app.js
curl -i -F 'file=@/path/to/image.png' http://127.0.0.1:8000/predict
curl -i -F 'file=@/path/to/short.mp4' 'http://127.0.0.1:8000/predict/video?pooling=mean'
curl -i -F 'file=@/path/to/short.mp4' 'http://127.0.0.1:8000/predict/video?pooling=topk&top_k=5'
```

Tests cover multipart routing, static assets, explicit demo output, label/score
semantics, invalid/empty/oversize files, missing checkpoints, actual generated
short-video decoding, pooling and inference softmax behavior. Generated clips
and tiny test models only verify plumbing, not detection accuracy.

The earlier browser checks used explicit demo mode and a generated two-second
video with both pooling methods. Those were plumbing checks, not evidence of
model accuracy. The current test suite also checks inference failures, nonfinite
model outputs, video grouping, source leakage and validation-only method choice.

Real-model checks still required:

1. Install the selected checkpoint and verify `/health` is ready with
   `is_placeholder: false`.
2. Upload a real and a generated image; compare app scores with the evaluation
   loader using identical weights and preprocessing.
3. Upload a short video; compare pooling with the shared offline scorer.
4. Capture a real browser walkthrough; do not present demo scores as predictions.

The real-checkpoint verifier starts a temporary HTTP server on CPU by default
and compares its scores with direct inference using the same checkpoint:

```bash
python scripts/verify_app_e2e.py --checkpoint checkpoints/resnet50_best.pth \
  --image /path/to/real.jpg --image /path/to/generated.jpg \
  --output results/app_e2e.json
```

It exercises both image uploads and mean/top-k video uploads, checks error
responses, rejects placeholders, and requires matching checkpoint SHA256 values.
Its video fixture is synthetic motion made from the input images. This verifies
the complete HTTP path but does not measure video detection accuracy. An
already-running server can be checked with `--base-url http://127.0.0.1:8000`.
The temporary server chooses an available localhost port and uses CPU inference
with two threads by default to reduce contention with training. Readiness polls
have short timeouts, and the verifier terminates its own server after finishing.

## Video-level comparison (#18)

`scripts/evaluate_video.py` compares both pooling methods on labelled videos or
precomputed per-frame scores. It groups by video rather than treating related
frames as independent samples. See [video scoring](video_scoring.md) for the
manifest contract, validation-only selection and test-set leakage checks.

## Assignment status and blockers

| Task | Implementation | Remaining dependency |
|---|---|---|
| #19 UI | Upload, score, loading/errors, accessibility, disclaimer | Review the completed UI |
| #20 model | Both validated loaders integrated; ResNet default based on updated comparison; checkpoint identity; no fallback | Selected checkpoint and its own real inference verification |
| #18 video scorer | Shared mean/top-k scorer and offline comparison with validation-only selection | Labelled independent validation/test video data for accuracy comparison |
| #21 video | Bounded decoding and shared mean/top-k integration | Real model/video verification; benchmark accuracy remains unmeasured |
| #27 ethics | Actual-results section in `report/main.tex` | Final report compilation and page-limit review |
| #28 narration | Script in `docs/presentation_narration.md` | Shailesh's on-camera recording; confirm Canvas time limit |

Integration code alone does not close the model/video assignments. Their
dependencies and real-model validation remain outstanding.

## Ethics evidence

- `results/in_distribution_predictions.csv`: recomputed false positives:
  ResNet 120/9,074 real images (1.32%); CLIP 416/9,074 (4.58%).
- `results/in_distribution_evaluation.csv`: clean accuracy 98.15% ResNet,
  95.34% CLIP; CIFAKE is 18,000/18,148 test images (99.2%).
- `results/cross_generator_evaluation.csv`, `holdout`: ResNet 71.8% and CLIP
  64.4% on the same 500 images. `holdout_full`: CLIP 65.32% accuracy and 42.53%
  fake recall on 6,000 Midjourney images. Compare the same-size holdouts when
  drawing a model-versus-model conclusion.
- `docs/subgroup_accuracy_report.md`: no demographic labels; ResNet false
  positives on BigGAN-set reals 4/37, CIFAKE 116/9,000. These source groups
  cannot establish demographic fairness; the BigGAN sample is small.
- `docs/robustness_summary.md`: cropping/resizing often cause missed fakes;
  heavy JPEG also causes false accusations. Transformations were evaluated
  individually in distribution, not jointly or on unseen generators.
