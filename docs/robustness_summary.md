# Robustness summary (issue #16)

> **Update:** the ResNet official Midjourney holdout result is now recorded:
> 71.8% accuracy versus CLIP's 64.4% on the same 500 images. References below
> to a pending ResNet holdout or a provisional CLIP demo choice are historical.
> Use [the current model comparison](model_comparison.md) for the final tradeoff:
> ResNet leads on shared clean/holdout tests; CLIP loses less accuracy under the
> isolated resize/crop tests. Crop percentages here denote retained area.

**Task:** write up which distortion (compression / resize / crop) hurts accuracy the most, and
whether the detector still holds up after social-media-style compression well enough to be useful.

This builds on esemfon's #14 run (ResNet-50, full 18,148-image test set,
`docs/robustness_evaluation_report.md`). I also ran the same 13 distortions on the **CLIP linear
probe**, so the write-up covers both models. CLIP is about 7x slower on my 8 GB Mac, so it ran
on a seeded, class-balanced **2,000-image subset** of the same test set. To keep the comparison
fair, ResNet's numbers below are recomputed on the exact same 2,000 images from its saved
per-image predictions (no re-run).

## Short answer

1. **Cropping hurts the most, for both models.** A 50% crop costs ResNet 37 points and CLIP 19;
   a 25% crop puts both near chance.
2. **Normal JPEG compression is fine.** At quality 70–90, the range platforms usually re-encode
   at, both models lose less than half a point. Only very heavy compression (quality 10) really
   hurts, and there CLIP is worse than ResNet.
3. **Resizing hurts ResNet about twice as much as CLIP** (13–14 points vs 6), and mild crops are
   much worse for ResNet (10–16 points vs 2–5).
4. **Is it useful after social-media compression?** On images from generators it was trained on,
   mostly yes: JPEG alone barely matters, and CLIP keeps about 88% accuracy through
   resize-style processing. But the bigger problem isn't compression, it's new generators.
   On unseen Midjourney images CLIP already drops to 65% *before* any compression (#15).
   So as a real social-media tool, neither model is reliable enough to label content on its own,
   which is why the demo shows a probability with a disclaimer instead of a verdict.

![Accuracy drop per distortion, both models](../results/robustness_comparison.png)

## Results on the same 2,000 images

Accuracy (%) and drop from the clean baseline (percentage points, positive = worse).

| distortion | ResNet-50 acc. | ResNet drop | CLIP acc. | CLIP drop | more robust |
|---|---|---|---|---|---|
| clean | 97.8 | 0 | 94.8 | 0 | |
| JPEG q90 | 97.4 | +0.4 | 95.0 | −0.2 | ~tie |
| JPEG q70 | 97.6 | +0.2 | 94.7 | +0.2 | tie |
| JPEG q50 | 96.0 | +1.8 | 91.1 | +3.7 | ResNet |
| JPEG q30 | 91.4 | +6.4 | 88.0 | +6.8 | ~tie |
| JPEG q10 | 81.8 | +16.0 | 66.7 | **+28.2** | ResNet |
| resize 192 | 85.0 | +12.8 | 88.8 | +6.1 | **CLIP** |
| resize 128 | 84.8 | +13.0 | 88.8 | +6.0 | **CLIP** |
| resize 64 | 83.7 | +14.1 | 88.3 | +6.6 | **CLIP** |
| resize 32 | 97.4 | +0.4 | 94.5 | +0.3 | tie (no-op for 32x32 CIFAKE) |
| crop 90% | 87.7 | +10.1 | 92.5 | +2.4 | **CLIP** |
| crop 75% | 81.7 | +16.1 | 89.7 | +5.2 | **CLIP** |
| crop 50% | 60.5 | **+37.3** | 75.9 | +18.9 | **CLIP** |
| crop 25% | 50.9 | **+46.9** | 53.6 | **+41.2** | both near chance |

Source: `results/robustness_summary.csv` (also has ROC-AUC and per-class accuracy). With 2,000
images, a single accuracy has a 95% CI of about ±1 pp near 95% and about ±2 pp near 60%. Both
models are scored on identical images, so differences of a few points or more between them are
real, not noise. "~tie" means within about 1 pp.

**The subset is representative.** ResNet's drops on these 2,000 images match its drops on the
full 18,148 within 1.6 pp for every setting (e.g. JPEG q10: 16.0 vs 17.4, crop 50%: 37.3 vs 38.9),
so CLIP's subset numbers should be close to what a full run would give.

## Ranking: what hurts the most

| rank | ResNet-50 (drop pp) | CLIP (drop pp) |
|---|---|---|
| 1 | crop 25% (46.9) | crop 25% (41.2) |
| 2 | crop 50% (37.3) | JPEG q10 (28.2) |
| 3 | crop 75% (16.1) | crop 50% (18.9) |
| 4 | JPEG q10 (16.0) | JPEG q30 (6.8) |
| 5 | resize 64 (14.1) | resize 64 (6.6) |

By family, averaged over levels: **crop** is worst for both (ResNet 27.6, CLIP 16.9),
then **resize** (ResNet 10.1, CLIP 4.7), then **JPEG** (ResNet 4.9, CLIP 7.7). JPEG is the only
family where CLIP is worse, and that's almost all from quality 10.

## Why it looks like this

**Under resizing and cropping, both models fail the same way: fakes start looking real.**
Real-image accuracy stays near or above its clean level (ResNet 98–100%, CLIP 94–99%, except ResNet
at a 25% crop, where it's 78% because that model is at chance overall) while fake accuracy falls. At a 25%
crop CLIP still gets 99% of real images right but only 8% of fakes. Blurring or zooming in removes
the fine detail that separates generated images, and both models then default to "real". That's
the same pattern as the Midjourney holdout (#15). **JPEG is different**: heavy compression adds
its own artifacts, and errors go both ways. At quality 50 CLIP actually flags more real photos
(87% correct) than it misses fakes (95% correct), and at quality 10 ResNet's real accuracy also
falls to 77%. So heavy JPEG can cause false accusations too. For a tool where falsely
accusing real creators is the bigger harm, that's the less damaging way to fail, but it also means
heavily processed fakes mostly get through.

**ResNet is sensitive to resampling, CLIP much less.** As esemfon pointed out in #14, the
"resize" test on 32x32 CIFAKE images is really an upscale-and-back round trip that removes almost
no information. ResNet still loses 13–14 points, so it's reacting to the slight blur/ringing that
bicubic resampling adds. A model fine-tuned end to end can latch onto very low-level pixel
statistics. CLIP's frozen features were learned on hundreds of millions of web images that
have all been resized and compressed many times, so that kind of processing barely changes the
embedding (6 points). Same story for mild crops (90%/75%), which also involve a resize back to
full size.

**CLIP is worse at extreme JPEG.** At quality 10 the 8x8 block artifacts and color banding are
strong enough to change what CLIP "sees" semantically, and our linear head was never trained on
anything like it (CLIP drops 28 points vs ResNet's 16). Its ROC-AUC there is still 0.78, so part of
it is a threshold shift, but it's a real weakness. Quality 10 is far below what platforms use, so
it matters less in practice.

**Much of the moderate damage is a threshold problem.** For resize and the 90%/75% crops, ROC-AUC
stays at 0.98–0.99 for both models, so they still *rank* images well. The scores just shift below the 0.5 cut-off. Training with these distortions as
augmentation, or calibrating the threshold on processed images, would recover a lot of it. The
25% crop is different: CLIP's AUC falls to 0.75 and ResNet's to 0.50, so the information is gone.

## Would it hold up on social media?

What a typical upload goes through: re-encoding as JPEG (roughly quality 70–85), downscaling to
the platform's max size, and sometimes a crop to a fixed aspect ratio.

- **JPEG at 70–90:** both models lose under 0.5 points. Not a concern.
- **Resizing:** ResNet drops to about 84–85%, CLIP holds at about 88–89%.
- **Mild crop (90%):** ResNet 87.7%, CLIP 92.5%.

So **for generators it was trained on, CLIP holds up reasonably well (high 80s to low 90s) under
realistic processing, and ResNet less so (mid 80s), even though ResNet is better on clean
images** (97.8% vs 94.8% here). The two results are related: ResNet's extra clean accuracy seems
to come partly from fragile low-level cues that processing destroys.

The bigger caveat is #15. On a generator neither model trained on, CLIP is at 65% with no
distortion at all, and most of that drop is missed fakes. Processing would only add to that.
Honest conclusion for the report and the demo: **the detector is a useful signal, not a verdict.**
It's fairly robust to normal compression, but it misses a lot of fakes from new generators and
from heavily processed images, and it should always be shown as a probability with a clear
disclaimer, which is what the proposal's ethics section asked for.

**For the demo (#20):** ResNet-50 is the better pick for clean images from known generators.
CLIP is the better pick for images that have been through social-media processing. Since the app
is meant for social-media content, I'd lean CLIP, or show both scores. But that should be decided
together with Mark's model comparison (#17) and ResNet's holdout number from #15, which is still
pending on the ResNet checkpoint.

## Limitations

- CLIP ran on 2,000 images, not the full 18,148 (hardware). The subset was checked against
  ResNet's full-set numbers above, but CLIP's numbers have wider CIs (±1–2 pp) than #14's.
- The test set is 99% CIFAKE (32x32), so "resize" is mostly resampling, not real resolution loss.
  #14's `resize_relative` test (real resolution loss) was not run for either model.
- Each distortion is tested alone. Real platforms stack them (resize + JPEG + crop), which would
  likely hurt more than any one alone.
- Robustness was only measured in-distribution. Robustness on the unseen Midjourney images
  (compression *and* a new generator) wasn't tested.
- Fixed 0.5 threshold for both models.

## Reproduce

```bash
# ResNet full run is from #14 (results/robustness_evaluation.csv)
# CLIP on the 2,000-image subset (~45 min on an M2 with enough free memory; resumable)
python scripts/evaluate_robustness.py --model clip_linear --limit 2000 \
    --distortions clean jpeg resize crop --results-dir results/robustness_clip_subset
python scripts/evaluate_robustness.py --verify --results-dir results/robustness_clip_subset

# side-by-side table + chart from the saved predictions (seconds)
python scripts/summarize_robustness.py
```

Outputs: `results/robustness_summary.csv`, `results/robustness_comparison.png`, and CLIP's
per-setting results/predictions/charts in `results/robustness_clip_subset/`.
