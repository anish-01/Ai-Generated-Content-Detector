# Demo application: running, verification and remaining work

## Run

From the repository root, activate the virtual environment, install
`requirements.txt` if needed, then run:

```bash
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. API docs are at <http://127.0.0.1:8000/docs>.
`/health` reports model readiness.

The default is `clip_linear`, following the issue #20 discussion and the
resizing/cropping results in `docs/robustness_summary.md`. This is provisional
pending Mark's #17 comparison. ResNet has higher clean accuracy and its
unseen-generator evaluation is incomplete; CLIP is not a universal winner.

Get `clip_linear_best.pth` from Anish and place it in `checkpoints/`.
CLIP's frozen encoder weights must also be available to `open_clip` (its first
load may download them). Restart after installing weights. Do not commit them.

```bash
# Explicit placeholder demo, never represented as real inference:
DETECTOR_MODEL=demo python -m uvicorn app.main:app --reload

# Real CLIP with an optional custom checkpoint:
DETECTOR_MODEL=clip_linear DETECTOR_CHECKPOINT=/path/to/clip_linear_best.pth python -m uvicorn app.main:app --reload

# Real ResNet, if its checkpoint is supplied:
DETECTOR_MODEL=resnet50 python -m uvicorn app.main:app --reload
```

`DETECTOR_DEVICE` accepts `cpu`, `mps`, `cuda` or `auto` (default: CUDA, MPS,
then CPU). Invalid or missing checkpoints produce an unavailable state and 503
prediction responses, never a silent placeholder fallback. Details go to the
server log.

## API and scoring

- `POST /predict`: multipart `file`; up to 20 MiB and 16 million pixels.
- `POST /predict/video`: multipart `file`; MP4/MOV/AVI, up to 50 MiB, 30 seconds,
  120 fps and 16 million pixels per frame. Codecs depend on OpenCV.
- `pooling=mean`: average all sampled frame probabilities.
- `pooling=topk&top_k=5`: average the five largest frame probabilities, or all
  available scores if fewer than five exist. Valid k: 1–30.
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
node --check app/static/app.js
curl -i -F 'file=@/path/to/image.png' http://127.0.0.1:8000/predict
curl -i -F 'file=@/path/to/short.mp4' 'http://127.0.0.1:8000/predict/video?pooling=mean'
curl -i -F 'file=@/path/to/short.mp4' 'http://127.0.0.1:8000/predict/video?pooling=topk&top_k=5'
```

Tests cover multipart routing, static assets, explicit demo output, label/score
semantics, invalid/empty/oversize files, missing checkpoints, actual generated
short-video decoding, pooling and inference softmax behavior. Generated clips
and tiny test models only verify plumbing, not detection accuracy.

Implementation verification: 18 app tests passed; JavaScript syntax check passed.
Browser checks in explicit demo mode passed for an image upload and a generated
two-second video using both mean and top-k pooling, with the placeholder and
experimental-video notices visible. No browser console errors were observed.
No real checkpoint was used. No LaTeX compiler is installed in this environment,
so full PDF rendering and the final nine-page main-text check remain unverified.

Real-model checks still required:

1. Install the selected checkpoint and verify `/health` is ready with
   `is_placeholder: false`.
2. Upload a real and a generated image; compare app scores with the evaluation
   loader using identical weights and preprocessing.
3. Upload a short video; compare pooling with Mark's #18 scorer.
4. Capture a real browser walkthrough; do not present demo scores as predictions.

## Assignment status and blockers

| Task | Implementation | Remaining dependency |
|---|---|---|
| #19 UI | Upload, score, loading/errors, accessibility, disclaimer | Review the completed UI |
| #20 model | Both validated loaders integrated; shared transforms; no fallback | Anish's checkpoint/encoder weights, Mark's #17 selection, real inference verification |
| #21 video | Bounded decoding and experimental mean/top-k | Mark's #18 sampling/pooling contract and comparison; real model/video verification |
| #27 ethics | Actual-results section in `report/main.tex` | Final report compilation and page-limit review |
| #28 narration | Script in `docs/presentation_narration.md` | Shailesh's on-camera recording; confirm Canvas time limit |

Integration code alone does not close the model/video assignments. Their
dependencies and real-model validation remain outstanding.

## Ethics evidence

- `results/in_distribution_predictions.csv`: recomputed false positives:
  ResNet 120/9,074 real images (1.32%); CLIP 416/9,074 (4.58%).
- `results/in_distribution_evaluation.csv`: clean accuracy 98.15% ResNet,
  95.34% CLIP; CIFAKE is 18,000/18,148 test images (99.2%).
- `results/cross_generator_evaluation.csv`, `holdout_full`: CLIP 65.32% accuracy
  and 42.53% fake recall on 6,000 Midjourney images; ResNet holdout pending.
- `docs/subgroup_accuracy_report.md`: no demographic labels; ResNet false
  positives on BigGAN-set reals 4/37, CIFAKE 116/9,000. These source groups
  cannot establish demographic fairness; the BigGAN sample is small.
- `docs/robustness_summary.md`: cropping/resizing often cause missed fakes;
  heavy JPEG also causes false accusations. Transformations were evaluated
  individually in distribution, not jointly or on unseen generators.
