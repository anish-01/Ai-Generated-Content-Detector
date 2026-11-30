# Subgroup accuracy report (issue #22)

**Task:** check whether the face data has subgroup labels (age, gender, etc.) and
compare accuracy across them. If there are no subgroup labels, record that
clearly as a limitation.

**Result: no demographic subgroup labels exist, so a demographic accuracy
comparison is not possible.** No face data is in any manifest either:
FaceForensics++ was audited (`docs/ffpp_audit.md`) but never extracted into
`data/ffpp/` or added to the splits, and no model was trained or tested on faces.
No demographic labels were inferred from image appearance. The only subgroups
the data records are **source dataset / generator** and **true class (real vs
fake)**, so accuracy is broken down by those instead (see [Results](#accuracy-by-available-non-demographic-groups)).

## 1. Subgroup label audit

`scripts/evaluate_subgroups.py` reads every dataset manifest in the repo and
checks each column name for a demographic term (age, gender, sex, race,
ethnicity, skin / skin tone, Fitzpatrick, demographic). It also counts rows that
come from face data (FF++). Output: `results/subgroup_label_audit.csv`.

| manifest | present | rows | columns | demographic columns | face rows |
|---|---|---|---|---|---|
| `splits/train.csv` | yes | 84,700 | image_path, label, source_dataset, generator, split, source_id, md5 | none | 0 |
| `splits/val.csv` | yes | 18,152 | same | none | 0 |
| `splits/test.csv` | yes | 18,148 | same | none | 0 |
| `splits/cross_generator_test.csv` | yes | 500 | same | none | 0 |
| `splits/excluded.csv` | yes | 0 | same + reason | none | 0 |
| `data/genimage/index.csv` | yes | 1,500 | path, label, generator, source_name | none | 0 |
| `data/ffpp/index.csv` | **no** | - | - | - | - |

Other places checked by hand:

| where | finding |
|---|---|
| `data/` | only `cifake/`, `genimage/` and the GenImage Hugging Face cache. No `data/ffpp/` and no FF++ videos anywhere in the project folder. |
| GenImage HF cache (`data/.hf_cache/.../manifest.json`) | per-generator shard lists and real/fake counts only. The `.arrow` shards themselves are not cached. |
| `scripts/extract_ffpp_frames.py` | the FF++ index it would write has `path, label, generator, video, source_video, frame, compression`. No demographic fields. |
| `docs/ffpp_audit.md` | video counts, durations, codecs and resolutions per folder. No demographic information. Only 307 real and 3 Deepfakes / 3 FaceShifter videos were complete on the machine that ran it. |
| code, docs, README | text search for age / gender / race / ethnicity / skin / demographic / subgroup / fairness found no subgroup data. The only mention is the proposal's Bias section (below). |
| `checkpoints/` | ResNet-50 checkpoints only (trained on CIFAKE + GenImage). No CLIP checkpoint (see issue #13) and no face model. |

**Why there are no labels:**

- **CIFAKE** is CIFAR-10 style 32x32 images of objects and animals, with
  Stable Diffusion fakes. Not face data, so it has no person-level labels.
- **GenImage** real images are ImageNet validation photos. The local index has
  only the generator and source file name.
- **FaceForensics++** is the only face dataset in the plan (proposal, video
  detection). Its official release identifies each clip by video ID and
  manipulation method and, as far as is known, has no age, gender or skin-tone
  annotations. Some researchers have published demographic annotations for FF++
  separately, but none are in this repo, and this report does not use or verify
  them. In any case, the FF++ frames were never extracted here.

Labels were **not** created by guessing age, gender or skin tone from the
images. That would produce unreliable sensitive labels and isn't a valid basis
for a fairness claim.

## 2. Accuracy by available (non-demographic) groups

Because there are no demographic labels, the breakdown uses the groups that are
recorded in `splits/test.csv`. The proposal's Bias section lists "image sources"
as a dimension to check, so this still covers part of it. The **false positive
rate** (real images flagged as AI-generated) is included because the proposal
treats false accusations of real creators as the main harm.

**Model:** ResNet-50, `checkpoints/resnet50_best.pth` (MD5
`288210d5e658ede62e83fd9bb3c8ce64`, epoch 3). The CLIP linear probe was not
evaluated in issue #13 (checkpoint missing), so it has no predictions to break
down.

**Data:** the saved issue #13 predictions (`results/in_distribution_predictions.csv`)
on all 18,148 images of `splits/test.csv`. The model was not re-run. Before
using the predictions, the script checks that:

- the test-set fingerprint equals the one recorded in `results/in_distribution_evaluation.csv`
  (`3d26f4af18594018003f4d09155fb04a`)
- every test row has exactly one prediction (no extras) and the labels match
- the recomputed overall accuracy (0.981486) and ROC-AUC (0.998427) match the saved issue #13 values

Prediction threshold: P(fake) >= 0.5 (argmax), the same as issue #13. 95% CIs are
Wilson score intervals. The "vs rest" p-value is a two-sided Fisher exact test
of the group's correct/incorrect counts against all other test images. It is
**not** corrected for multiple comparisons. A group is marked *small* if it has
fewer than 100 images or its CI is wider than +/- 5 points.

### By source / generator

| group | images | accuracy | 95% CI | diff vs overall | FPR (real flagged fake) | fake recall | ROC-AUC | p vs rest | small |
|---|---|---|---|---|---|---|---|---|---|
| **all** | 18,148 | **98.15%** | 97.94-98.33 | - | 1.32% (120/9,074) | 97.62% | 0.9984 | - | |
| CIFAKE | 18,000 | 98.18% | 97.98-98.37 | +0.03 pp | 1.29% (116/9,000) | 97.66% | 0.9985 | 0.0018 | |
| GenImage BigGAN | 74 | 94.59% | 86.91-97.88 | -3.55 pp | 10.81% (4/37) | 100.00% | 1.0000 | 0.048 | **yes** |
| GenImage SD v1.4 | 74 | 93.24% | 85.14-97.08 | -4.91 pp | 0.00% (0/37) | 86.49% | 0.9540 | 0.012 | **yes** |

### By true class

| group | images | accuracy | 95% CI | diff vs overall |
|---|---|---|---|---|
| real (accuracy = 1 - FPR) | 9,074 | 98.68% | 98.42-98.89 | +0.53 pp |
| fake (accuracy = recall) | 9,074 | 97.62% | 97.29-97.91 | -0.53 pp |

### By source x class

| group | images | correct | accuracy | 95% CI | small |
|---|---|---|---|---|---|
| CIFAKE real | 9,000 | 8,884 | 98.71% | 98.46-98.92 | |
| CIFAKE fake | 9,000 | 8,789 | 97.66% | 97.32-97.95 | |
| GenImage BigGAN real | 37 | 33 | 89.19% | 75.29-95.71 | **yes** |
| GenImage BigGAN fake | 37 | 37 | 100.00% | 90.59-100.00 | **yes** |
| GenImage SD v1.4 real | 37 | 37 | 100.00% | 90.59-100.00 | **yes** |
| GenImage SD v1.4 fake | 37 | 32 | 86.49% | 72.02-94.09 | **yes** |

Source: `results/subgroup_accuracy.csv`. These counts were also recomputed in a
separate pass that joins the predictions CSV with `splits/test.csv` directly,
and they match. They also match the per-source accuracies already in
`docs/in_distribution_evaluation_report.md`.

### What the numbers show

- **The overall result is effectively the CIFAKE result.** CIFAKE is 99.2% of the
  test set (18,000 / 18,148), so the overall 98.15% says almost nothing about
  GenImage.
- **GenImage accuracy is 3.5-5 points lower than CIFAKE, but the groups are
  tiny.** With 74 images per generator, one image is 1.35 points, and both
  CIs (about 85-98%) are wide. The uncorrected Fisher p-values (0.048 and 0.012)
  suggest a real gap, but with several comparisons and n = 74 this is weak
  evidence. It shouldn't be reported as a firm difference.
- **The errors go in different directions per generator.** On BigGAN the model
  flags 4 of 37 real photos as fake (10.8% FPR, the false-accusation case),
  versus 1.3% on CIFAKE. On SD v1.4 it never flags a real photo but misses 5 of
  37 fakes. Each of these is based on 37 images (CIs about 75-96% and 72-94%).
- **On CIFAKE, fakes are missed slightly more often than reals are flagged**
  (2.34% vs 1.29%). With 9,000 per class, the CIs don't overlap, so this
  imbalance is reliable for CIFAKE.
- GenImage reals (JPEG) and fakes (PNG) differ in file format (README), so the
  GenImage groups may partly measure format rather than content.

## 3. Limitations

1. **No demographic subgroup labels (main limitation).** None of the datasets in
   the repo has age, gender, skin-tone or similar labels, and the only face
   dataset (FF++) was never extracted or used for training or testing. So this
   project **cannot say whether the detector works equally well for different
   groups of people**. The proposal's Bias section said performance would be
   checked "across available subgroups where the data allows". Here the data
   doesn't allow it, and that should be stated in the final report and the ethics
   section (#27).
2. **Labels were not inferred.** Guessing sensitive attributes from images would
   be unreliable and isn't an acceptable basis for a fairness claim, so it was
   not done.
3. **Small groups.** The GenImage groups have 74 images (37 per class), so their
   accuracies have CIs about +/- 5-11 points. Only the CIFAKE and class-level
   comparisons have enough data to be reliable.
4. **One model only.** The CLIP linear probe has no test predictions (issue #13
   blocker), so it can't be compared across groups.
5. **In-distribution test only.** The Midjourney holdout (#15) has no results
   yet. Source groups there could be added with the same script once
   predictions exist.
6. **Source groups are not demographic groups.** "Source/generator" captures
   image style, resolution and file format. It is not a stand-in for people.

### What would be needed for a demographic check

- Extract the FF++ frames (`scripts/extract_ffpp_frames.py`) and evaluate a model on them.
- Get demographic labels from a documented, consented source, e.g. dataset-provided
  or published annotations with a clear license, joined on FF++ video ID. Then
  check how they were collected and how reliable they are.
- With labels in place, add the column to the frame index and rerun this
  breakdown. Group by `source_video` (not frame) so the sample size reflects
  independent clips.

## Output files

| file | content |
|---|---|
| `results/subgroup_label_audit.csv` | per manifest: present, rows, columns, demographic columns found, face rows |
| `results/subgroup_accuracy.csv` | per model x grouping x group: n, n_real, n_fake, n_correct, accuracy, Wilson 95% CI, real accuracy, FPR, fake recall, ROC-AUC (both classes only), diff vs overall (pp), Fisher p vs rest, small flag, test fingerprint |

## Code and tests

- `scripts/evaluate_subgroups.py` reuses `scripts/evaluate_in_distribution.py`
  for loading and validating the test manifest, the test fingerprint, metric
  computation (`compute_metrics`) and CSV writing.
- `tests/test_evaluate_subgroups.py` has 18 tests: demographic-column detection
  (including false positives like `image`/`stage`), manifest audit (missing
  files, face rows), Wilson CI known values, per-class rates, the small-group
  rule, groups partitioning the test set, prediction/manifest alignment and
  mismatch errors, and real-data checks (no demographic columns in the real
  manifests, saved predictions reproduce issue #13, saved subgroup table is
  internally consistent).

`python -m unittest tests.test_split_datasets tests.test_evaluate_in_distribution tests.test_evaluate_robustness tests.test_evaluate_subgroups`
gives **108 tests, all passed** (18 new, 90 existing), none skipped.

## Reproduce

```bash
source .venv/bin/activate
python scripts/evaluate_subgroups.py              # audit + breakdown, writes results/subgroup_*.csv
python -m unittest tests.test_evaluate_subgroups -v
```

Needs `splits/test.csv`, the test images (or `--no-file-check`), and the issue #13
outputs in `results/`. Takes a few seconds; no GPU or model loading.
