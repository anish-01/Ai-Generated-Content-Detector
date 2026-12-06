# Model comparison and deployment decision

This comparison uses the team's saved benchmark outputs. A recreated deployment
checkpoint is a separate training run and must receive its own evaluation; its
performance must not be assumed equal to the values below.

## Shared image tests

| Test | ResNet-50 | CLIP ViT-L/14 + linear | Interpretation |
|---|---:|---:|---|
| Clean in-distribution accuracy, 18,148 images | 98.15% | 95.34% | ResNet leads by 2.81 percentage points |
| Clean in-distribution ROC-AUC | 0.998427 | 0.990546 | Both rank these images well |
| False positives among 9,074 real test images | 120 (1.32%) | 416 (4.58%) | CLIP flags more real images at the fixed threshold |
| Official Midjourney holdout accuracy, same 500 images | 71.80% | 64.40% | ResNet leads by 7.40 percentage points |
| Official holdout ROC-AUC | 0.804624 | 0.747352 | ResNet also leads in threshold-independent ranking |
| Official holdout real-image accuracy, 250 images | 89.2% | 87.6% | Most real images remain correctly classified |
| Official holdout fake-image recall, 250 images | 54.4% | 41.2% | Both miss many unseen-generator fakes |
| Drop from each model's clean baseline to official holdout | 26.35 pp | 30.94 pp | Neither generalizes reliably here |

Sources: `results/in_distribution_evaluation.csv`, saved per-image predictions,
and `results/cross_generator_evaluation.csv`. Both official holdout rows use
the same set fingerprint and labels. These results do **not** reproduce the
expected CLIP cross-generator advantage in this particular training setup.

CLIP also has a larger 6,000-image Midjourney run: 65.3167% accuracy, 0.744793
ROC-AUC and 42.5333% fake recall. ResNet was not evaluated on that full set or
the JPEG-control set, so neither is a paired model comparison. On the official
500 images, JPEG q95 re-encoding changes CLIP accuracy from 64.4% to 63.6%.
This limited control does not prove that format shortcuts are absent.

## Processing tradeoffs

On the same class-balanced 2,000-image subset, clean accuracy is 97.75% ResNet
and 94.85% CLIP. The saved robustness comparison shows smaller CLIP accuracy
losses under resizing and cropping, but a larger loss under extreme JPEG q10.
For example, resizing to 64 pixels and back costs about 14.1 points for ResNet
and 6.6 for CLIP; retaining half the image area costs about 37.3 and 18.9 points.
JPEG q10 costs about 16.0 and 28.2 points respectively.

Crop fractions in these experiments refer to retained **area**. The experiment
uses `scripts/evaluate_robustness.py`'s `CropArea`, whose side lengths scale by
the square root of the area fraction. This differs from the standalone
`models.dataset.center_crop` helper. Resize tests on 32×32 CIFAKE images often
measure a resampling round trip rather than a genuine reduction in resolution.
Operations were tested individually in distribution, not as a complete social
platform pipeline or jointly with an unseen generator.

## Decision and limits

Use ResNet-50 as the image-demo default: it has higher clean accuracy, fewer
false positives, and better performance on the shared unseen-generator test.
Retain CLIP as a selectable comparison when studying sensitivity to resizing
and cropping. This is an evidence-based choice for these experiments, not a
claim that ResNet is universally better or that CLIP is ineffective elsewhere.

The test set is 99.2% CIFAKE; each in-distribution GenImage source has only 74
images. Only Midjourney is held out. Neither model's softmax scores have been
calibrated for arbitrary uploads. A high score does not prove AI generation and
a low score does not prove authenticity. Video aggregation remains experimental
until evaluated on independent labeled videos.

## Recorded-result checks

The ResNet official holdout prediction file contains 500 rows, with 250 real
and 250 fake labels. Its recorded counts are 223 correctly classified real
images, 136 correctly classified fake images, 27 false positives and 114 false
negatives: 359/500 = 71.8%. The corresponding CLIP file has 219 correctly
classified real images and 103 correctly classified fake images: 322/500 =
64.4%. Exact prediction-derived metrics should be checked before submission
using the repository's evaluation tests. No missing checkpoint was replaced by
an estimated benchmark number.
