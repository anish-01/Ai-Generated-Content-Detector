# Real or Generated? AI-Generated Image Detector

A lightweight detector that estimates the probability that an image was made by AI. We compare
two approaches trained on the same data:

- **ResNet-50**, fine-tuned end to end
- **CLIP ViT-L/14**, kept frozen, with a linear classifier on top

Both are tested on three questions: how accurate they are on familiar data, how well they handle
an AI generator they never saw in training (Midjourney), and how much social-media style
compression, resizing and cropping hurt them. A small FastAPI web app lets you upload an image or
a short video and returns a probability with a clear disclaimer.

CSCE 4201 Introduction to AI, Fall 2026, University of North Texas, Group 10.
Full write-up: [report/final_report.pdf](report/final_report.pdf)

## Key results

| | ResNet-50 | CLIP + linear |
|---|---|---|
| In-distribution accuracy (18,148 test images) | **98.15%** | 95.34% |
| In-distribution ROC-AUC | **0.998** | 0.991 |
| Unseen generator: Midjourney accuracy (500 images) | **71.8%** | 64.4% |
| Unseen generator: Midjourney ROC-AUC | **0.805** | 0.747 |
| Accuracy drop, JPEG quality 70 | 0.2 pp | 0.2 pp |
| Accuracy drop, resize to 128 px and back | 13.0 pp | **6.0 pp** |
| Accuracy drop, 50% center crop | 37.3 pp | **18.9 pp** |

Robustness numbers use the same class-balanced 2,000-image test subset for both models.

**Takeaways**
- ResNet-50 is more accurate on clean images and on the unseen generator.
- CLIP holds up about twice as well when images are resized or cropped.
- Normal JPEG compression (quality 70–90) barely matters for either model.
- Both models miss many images from a generator they haven't seen. The output is a useful
  signal, not a verdict, which is why the app shows a probability and a disclaimer.

![Accuracy in-distribution vs. on the unseen Midjourney generator](results/cross_generator_accuracy.png)

## Project structure

```
app/        FastAPI backend and web UI (image + short-video upload)
models/     dataset/preprocessing, ResNet-50 and CLIP linear-probe models
scripts/    data download, splitting, training and evaluation scripts
splits/     train / val / test manifests and the Midjourney holdout
results/    evaluation outputs: metrics CSVs, per-image predictions, charts
docs/       detailed reports for each experiment
report/     final report (LaTeX source and PDF)
tests/      unit and integration tests
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # exact tested versions: requirements-lock.txt
python -m unittest discover -s tests
```

## Run the demo app

```bash
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> and upload an image or a short video. The app uses ResNet-50 and
needs the weights at `checkpoints/resnet50_best.pth` (not stored in Git, see
[Recreating the ResNet-50 checkpoint](#recreating-the-resnet-50-checkpoint)). Without weights, it
reports that the model is unavailable instead of making up a score. For a UI-only preview with
clearly labeled placeholder scores, run `DETECTOR_MODEL=demo python -m uvicorn app.main:app`.

Videos are scored by sampling frames and pooling their scores (mean or top-k). See
[docs/demo_app.md](docs/demo_app.md) and [docs/video_scoring.md](docs/video_scoring.md).

## Detailed reports

| Topic | Report |
|---|---|
| Dataset audit and splits | [cifake_audit.md](docs/cifake_audit.md), [ffpp_audit.md](docs/ffpp_audit.md), [dataset_split_report.md](docs/dataset_split_report.md) |
| In-distribution evaluation | [in_distribution_evaluation_report.md](docs/in_distribution_evaluation_report.md) |
| Unseen generator (Midjourney) | [cross_generator_evaluation_report.md](docs/cross_generator_evaluation_report.md) |
| Robustness | [robustness_evaluation_report.md](docs/robustness_evaluation_report.md), [robustness_summary.md](docs/robustness_summary.md) |
| Subgroup accuracy | [subgroup_accuracy_report.md](docs/subgroup_accuracy_report.md) |
| Model comparison | [model_comparison.md](docs/model_comparison.md) |
| Original proposal | [project_proposal.pdf](docs/project_proposal.pdf) |

## Recreating the ResNet-50 checkpoint

```bash
python scripts/restore_training_data.py      # re-downloads data and checks it against the split hashes
python scripts/split_datasets.py --verify-only
python scripts/train_resnet50.py --results-dir results/retrained_resnet50
```

A retrained checkpoint is a new model run. The benchmark tables above come from the original
checkpoint; the retrained run's own results are in `results/retrained_resnet50/`. To check the
app against direct model inference:

```bash
python scripts/verify_app_e2e.py --checkpoint checkpoints/resnet50_best.pth \
  --image /path/to/real.jpg --image /path/to/generated.png
```

## Data

### GenImage subset

```bash
python scripts/download_genimage.py                  # SD v1.4, Midjourney, BigGAN, 3000 real + 3000 fake each
python scripts/download_genimage.py --per-class 1000 # smaller if you're short on disk
```

This pulls from the [nebula/GenImage-arrow](https://huggingface.co/datasets/nebula/GenImage-arrow) mirror on Hugging Face (GenImage test set, split by generator) and only downloads the shards it needs. Images end up in `data/genimage/<generator>/{real,fake}/` with an index at `data/genimage/index.csv` (`path,label,generator,source_name`). label is 0 = real, 1 = fake.

Couple things to keep in mind:
- The "real" half of every GenImage generator is ImageNet val photos, so the same real photo can show up under more than one generator. Dedupe on `source_name` when splitting so it doesn't leak between train and test.
- Real images are JPEG and the fakes are PNG, so a model can exploit format artifacts. JPEG controls test sensitivity to this shortcut; they do not establish that the shortcut has been eliminated.

### FaceForensics++ frames

FF++ has to be requested and downloaded with the official script first. Then pull ~1 frame per second from each video:

```bash
# try it on one video per folder first and check the output + disk estimate
python scripts/extract_ffpp_frames.py --ffpp-root /path/to/FaceForensics --limit 1 --out data/ffpp_test
# full run (resumable: rerun after an interruption and finished videos are skipped)
python scripts/extract_ffpp_frames.py --ffpp-root /path/to/FaceForensics --workers 8
```

Frames go to `data/ffpp/{real,fake}/<source or method>/<video>/<video>_f<frame>.png` with an index at `data/ffpp/index.csv` (`path,label,generator,video,source_video,frame,compression`). Defaults are c23 and lossless PNG; `--format jpg` is much smaller but adds a second round of compression. Split by `source_video`, not by frame. Frames from one clip are near-duplicates, and fake `000_003` shares its background with real `000`.

### CIFAKE

```bash
python scripts/check_cifake.py            # audit CIFAKE (temp ~110 MB download, deleted after)
python scripts/check_cifake.py --seed 7   # different visual sample
```

Downloads the public [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) zip to a temp file (no Kaggle login needed), reads the images straight from the zip without extracting them, then deletes it. It counts REAL/FAKE per split, opens every image, looks for duplicates, writes 20 REAL + 20 FAKE contact sheets to `docs/cifake_samples/`, and saves the results to `docs/cifake_audit.md`. Only needs Pillow (`pip install pillow`). Results: 50k/50k train, 10k/10k test, no corrupt files.

For the committed train/validation/test splits, use the manifest-preserving
recovery command below. The older Kaggle download endpoint currently returns
404; recovery uses the authors' CIFAKE archive and verifies the original hashes.

```bash
python scripts/restore_training_data.py
python scripts/split_datasets.py --verify-only
```

## Train / val / test split

```bash
python scripts/download_genimage.py --per-class 250   # small GenImage subset (~0.4 GB)
python scripts/split_datasets.py                      # writes splits/*.csv + docs/dataset_split_report.md
python scripts/split_datasets.py --verify-only        # re-run the leakage checks
python -m unittest tests.test_split_datasets -v
```

CIFAKE + GenImage are split 70/15/15 (seed 42, stratified by dataset/generator/label) into `splits/train.csv`, `val.csv` and `test.csv`. Midjourney is held out completely in `splits/cross_generator_test.csv` for the cross-generator test. Identical files (MD5) and GenImage reals that share an ImageNet `source_name` always stay in one split, and anything that overlaps the held-out generator is dropped from the normal splits (listed in `splits/excluded.csv`). Near-duplicates aren't detected. Details and counts are in `docs/dataset_split_report.md`.

```python
train = RealFakeDataset("splits/train.csv", model="resnet", train=True)
cross = RealFakeDataset("splits/cross_generator_test.csv", model="clip")
```

## Preprocessing

`models/dataset.py` has one `RealFakeDataset` that both models use. It resizes to 224x224 and normalizes with ImageNet stats for ResNet or CLIP stats for CLIP.

```python
from models.dataset import RealFakeDataset, make_loader, jpeg

train = RealFakeDataset("data/genimage/index.csv", model="resnet", train=True, exclude=["midjourney"])
heldout = RealFakeDataset("data/genimage/index.csv", model="clip", generators=["midjourney"])
compressed = RealFakeDataset("data/genimage/index.csv", model="clip", distortion=jpeg(50))
loader = make_loader(train, batch_size=64, shuffle=True)
```

It takes an index CSV, a folder (anything with `real/` and `fake/` subfolders, including CIFAKE's `REAL/FAKE`), or a list of row dicts. If the CSV has a `split` column you can filter with `split="train"`. There's also `downscale(scale)` and `center_crop(frac)` for the robustness tests.

Sanity check: `python -m models.dataset data/genimage/index.csv`

## Models

### CLIP linear probe

Frozen CLIP ViT-L/14 (OpenAI weights) with one linear layer on top, following Ojha et al. 2023. CLIP itself is never trained. Every image gets embedded once, and then a logistic regression is fit on those embeddings.

```bash
python scripts/train_clip_linear.py                    # ViT-L/14, ~2.5 h on an M2 (mostly embedding images)
python scripts/train_clip_linear.py --arch ViT-B-16    # ~30 min, a bit weaker
python scripts/train_clip_linear.py --limit-train 256 --limit-val 128   # smoke test
```

Embeddings get cached in `features/` and saved as it goes, so if it gets interrupted just rerun the same command and it continues where it stopped. After that it tries a few regularization strengths (C) and keeps the one with the lowest val loss. It never touches the test split or the Midjourney holdout.

Outputs: `checkpoints/clip_linear_best.pth` (just the linear head, CLIP weights get downloaded by open_clip), `results/clip_linear_c_sweep.csv` and `.png`.

Using it (outputs 2 logits like the ResNet, 0 = real, 1 = fake):

```python
from models.clip_linear import load_clip_linear
from models.dataset import RealFakeDataset, make_loader

model = load_clip_linear("checkpoints/clip_linear_best.pth", device)
ds = RealFakeDataset("splits/test.csv", model="clip")   # model="clip" for CLIP normalization
for x, y in make_loader(ds):
    p_fake = model(x.to(device)).softmax(1)[:, 1]
```

Val results (ViT-L/14, picked C=100 by val loss):

| | accuracy | ROC-AUC |
|---|---|---|
| all of val (18,152) | 95.74% | 0.9913 |
| CIFAKE (18,000) | 95.77% | |
| GenImage BigGAN (76) | 96.05% | |
| GenImage SD 1.4 (76) | 88.16% | |

The curve basically flattens out past C=3, and train/val stay close the whole way, so it's not overfitting (makes sense, it's only 769 parameters). Heads up that the GenImage val sets are tiny, so those two numbers are noisy. The real test is the Midjourney holdout in #15.


## Team

| Member | Main work |
|---|---|
| Esemfon Edet Edet | CIFAKE audit, train/val/test splits, ResNet-50 training, in-distribution, robustness and subgroup evaluation |
| Anish Jaiswal | GenImage download, preprocessing pipeline, CLIP linear probe, cross-generator evaluation, robustness summary, final report |
| Mark Oluoni | FaceForensics++ audit and frame extraction, evaluation script, model comparison, video scoring, demo fixes, presentation video |
| Shailesh Yadav | Repo setup, web app and upload UI, real-model and video integration, ethics section, narration |

## References

- Bird and Lotfi, *CIFAKE*, IEEE Access 2024
- Zhu et al., *GenImage*, NeurIPS 2023 Datasets and Benchmarks
- Wang et al., *CNN-generated images are surprisingly easy to spot... for now*, CVPR 2020
- Ojha, Li and Lee, *Towards Universal Fake Image Detectors*, CVPR 2023
- Radford et al., *CLIP*, ICML 2021

Full list in [report/references.bib](report/references.bib).
