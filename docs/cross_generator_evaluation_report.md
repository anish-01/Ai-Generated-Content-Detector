# Cross-generator evaluation report (issue #15)

**Task:** run both models on the generator we held out (Midjourney) and compare the accuracy drop
against the in-distribution numbers from issue #13.

**Status: both models have official 500-image holdout results.** ResNet-50's
recorded run was merged in the team's holdout-results update. It reaches 71.80%
accuracy and 0.804624 ROC-AUC versus CLIP's 64.40% and 0.747352 on the identical
500 images. CLIP additionally has 6,000-image and JPEG-control runs; those are
not paired ResNet comparisons. The original trained checkpoint files remain
separately distributed. See [the current model comparison](model_comparison.md).

## Headline

On the paired official holdout, **ResNet-50 outperforms CLIP by 7.4 percentage
points (71.8% vs 64.4%)**. Fake recall is 54.4% and 41.2%, respectively; both
miss many generated images. Their clean-to-official-holdout drops are 26.35 and
30.94 percentage points.

CLIP drops from **95.3% in-distribution to 65.3% on Midjourney** (6,000 images), a 30-point
drop. Against the fairer reference, the GenImage part of the in-distribution test set (88.5%),
the drop is about 23 points. Almost all of the loss comes from **Midjourney fakes being called
real**: 88% of real photos are still classified correctly, but only 42% of fakes are caught.

![Cross-generator accuracy](../results/cross_generator_accuracy.png)

## Results

| model | eval set | images | accuracy | 95% CI | ROC-AUC | real acc. | fake acc. |
|---|---|---|---|---|---|---|---|
| CLIP ViT-L/14 + linear | in-distribution test (#13) | 18,148 | 95.34% | ±0.3 | 0.9905 | | |
| | in-dist, GenImage part only | 148 | 88.51% | ±5.1 | | | |
| | **Midjourney holdout** (official) | 500 | **64.40%** | ±4.2 | 0.7474 | 87.6% | 41.2% |
| | **Midjourney holdout (full)** | 6,000 | **65.32%** | ±1.2 | 0.7448 | 88.1% | 42.5% |
| | holdout, every image re-saved as JPEG | 500 | 63.60% | ±4.2 | 0.7621 | 90.4% | 36.8% |
| ResNet-50 (fine-tuned) | in-distribution test (#13) | 18,148 | 98.15% | ±0.2 | 0.9984 | | |
| | in-dist, GenImage part only | 148 | 93.92% | ±3.9 | | | |
| | Midjourney holdout | 500 | **71.80%** | ±3.9 | **0.8046** | 89.2% | 54.4% |

Source: `results/cross_generator_evaluation.csv` (in-distribution rows from
`results/in_distribution_evaluation.csv`). The 95% CIs are normal-approximation binomial intervals.

### Accuracy drop

| model | reference | reference acc. | holdout acc. | drop |
|---|---|---|---|---|
| CLIP | all in-distribution test | 95.34% | 65.32% | **30.0 pp** |
| CLIP | GenImage part of test | 88.51% | 65.32% | **23.2 pp** |
| ResNet-50 | all in-distribution test | 98.15% | 71.80% (official 500) | **26.35 pp** |
| ResNet-50 | GenImage part of test | 93.92% | 71.80% (official 500) | **22.12 pp** |

I report both references on purpose. The full in-distribution test set is 99% CIFAKE (32x32
CIFAR-style images), which looks nothing like Midjourney's 1024px renders. The GenImage part
(BigGAN + SD 1.4 with ImageNet reals) is the closest in-distribution comparison, but it's only
148 images, so its number is noisy (±5 pp).

## What the numbers say

**CLIP does not generalize well to Midjourney with our training data.** 65% is clearly above
chance (the CI doesn't come close to 50%), so it learned *something* that carries over, but it's
far from usable. This is weaker than what Ojha et al. (2023) report for CLIP linear probes. The
likely reason is what we trained on. 99% of our training set is CIFAKE, which is 32x32 images
from one generator (SD 1.4), and there were only 700 GenImage images. Ojha et al. trained on
hundreds of thousands of 256px ProGAN images across 20 object categories. A linear probe can only learn the real-vs-fake direction
its training data shows it, and ours mostly shows "tiny SD 1.4 images".

**It fails by missing fakes, not by flagging real photos.** Real accuracy stays high (88%) while
fake accuracy is 42%. The median P(fake) for a Midjourney fake is 0.19. This describes the score
distribution and does not establish probability calibration. For a social-media tool this is the "safer" way to fail
(few false accusations against real creators, which the ethics section cares about), but it means
most Midjourney content would get through.

**It's not just a threshold problem.** ROC-AUC is 0.745, so the model ranks fakes above reals only
about 75% of the time. If I pick the best possible threshold *using the holdout labels* (cheating,
so this is only an upper bound), accuracy only gets to about 68–69%. Recalibrating can't fix it.
The features just don't separate Midjourney well.

**JPEG-control sensitivity is small here.** GenImage reals are JPEG and fakes are PNG, so I re-ran the
official holdout with every image re-encoded as JPEG q95 (same format for both classes). Accuracy
is basically unchanged (63.6% vs 64.4%, well inside the ±4.2 pp CI) and ROC-AUC goes up slightly.
This control does not reveal a large format effect in these cases, but cannot
rule out compression shortcuts in other settings.

**The official 500-image holdout is representative.** The full 6,000-image set gives 65.3% vs
64.4%, within the official set's CI, so the smaller split from #2 isn't giving a misleading number.
It's just noisier.

## Eval sets

| set | images | what it is |
|---|---|---|
| `holdout` | 500 (250/250) | `splits/cross_generator_test.csv` from #2, the official holdout everyone uses |
| `holdout_full` | 6,000 (3,000/3,000) | every Midjourney image from `scripts/download_genimage.py`, after dropping anything that shares a path, file MD5 or ImageNet source id with train/val/test or `splits/excluded.csv` (0 dropped). Superset of `holdout` (checked in code) |
| `holdout_jpeg` | 500 | `holdout` with every image JPEG-encoded at q95 in memory before preprocessing (the #14 JPEG code) |

No Midjourney image was ever in train/val/test. #2 enforces that, and the script re-checks it for
the full set.

## Method

- `scripts/evaluate_cross_generator.py` reuses #13's checkpoint loaders, metrics and validation
  checks, and #14's `predict()` and JPEG code, so the preprocessing, metrics and P(fake)
  definition are identical to the in-distribution numbers. Preprocessing: bicubic resize to 224,
  center crop 224, CLIP normalization, no augmentation.
- Accuracy uses argmax (equivalent to P(fake) >= 0.5). ROC-AUC uses the continuous P(fake).
- The in-distribution reference is recomputed from #13's saved per-image predictions (and checked
  against #13's summary), so the GenImage-only number comes from the same run.
- `drop_pp = (reference accuracy - holdout accuracy) x 100`, positive = worse.
- Each (model, set) result is saved as soon as it finishes, and finished ones are skipped on
  re-run. A model with a missing checkpoint is recorded as `blocked`, never estimated.
- Ran on an 8 GB M2 (MPS). CLIP ViT-L/14 took about 2 h for the 6,000 full-resolution images
  because the machine was short on memory.

## Also done here: CLIP in-distribution numbers for #13

#13 had CLIP marked `blocked` because its checkpoint was only on my machine. I ran
`scripts/evaluate_in_distribution.py --models clip_linear` on the exact same 18,148 test images
(fingerprint `3d26f4af1859` matches ResNet's) and merged the rows into the #13 result files next
to the ResNet rows:

| model | accuracy | ROC-AUC | CIFAKE | GenImage BigGAN | GenImage SD 1.4 |
|---|---|---|---|---|---|
| ResNet-50 | **98.15%** | **0.9984** | 98.18% | 94.59% | 93.24% |
| CLIP + linear | 95.34% | 0.9905 | 95.40% | 93.24% | 83.78% |

So ResNet-50 is better in-distribution. This also settles #14's provisional model choice:
ResNet-50 was the right model to stress-test.

## Limitations

- ResNet-50 was evaluated on the official 500-image holdout, not CLIP's full
  6,000-image or JPEG-control sets. The shared holdout favors ResNet by 7.4
  percentage points; this cannot establish general superiority across generators.
- Only one unseen generator (Midjourney). A different holdout could behave differently.
- The in-distribution GenImage reference is 148 images (±5 pp).
- Training data is dominated by 32x32 CIFAKE, which probably hurts both models' generalization
  to high-resolution generators more than it would in the papers we cite.
- Fixed 0.5 threshold. The oracle-threshold number above is an upper bound, not a usable result.

## Output files

| file | content |
|---|---|
| `results/cross_generator_evaluation.csv` | one row per (model, eval set): accuracy, ROC-AUC, per-class accuracy, in-dist references and drops, checkpoint MD5, set fingerprint |
| `results/cross_generator_predictions/*.csv.gz` | per-image predictions (path, label, pred, P(fake)) |
| `results/cross_generator_accuracy.png` | the chart above |

## Reproduce

```bash
python scripts/evaluate_cross_generator.py                       # both models, all three sets (resumable)
python scripts/evaluate_cross_generator.py --models resnet50     # add ResNet once checkpoints/resnet50_best.pth exists
python scripts/evaluate_cross_generator.py --charts-only
python -m unittest tests.test_evaluate_cross_generator -v        # 8 tests
```

`holdout_full` needs the full GenImage download (`python scripts/download_genimage.py`, default
3000 per class). Use `--sets holdout holdout_jpeg` if you only have the 250-per-class subset.
