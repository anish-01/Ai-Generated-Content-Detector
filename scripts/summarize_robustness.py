"""Summarize the robustness results for both models (issue #16).

#14 ran ResNet-50 on the full 18,148-image test set. CLIP ViT-L/14 is ~7x
slower on my 8 GB Mac, so it was run on a seeded, class-balanced 2,000-image
subset of the same test set:

    python scripts/evaluate_robustness.py --model clip_linear --limit 2000 \
        --distortions clean jpeg resize crop --results-dir results/robustness_clip_subset

To compare the two models on identical images, this script takes ResNet's
saved per-image predictions from the full run and keeps only the rows that are
in CLIP's 2,000-image subset. No model is re-run here; everything is computed
from saved predictions, so it takes a few seconds.

Outputs:
    results/robustness_summary.csv     one row per setting: ResNet (full + subset) and CLIP (subset)
    results/robustness_comparison.png  accuracy drop per setting, both models on the same subset

Usage:
    python scripts/summarize_robustness.py
"""

import csv
import gzip
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_in_distribution as ev  # noqa: E402
import evaluate_robustness as rb  # noqa: E402

FULL_DIR = ROOT / "results"
CLIP_DIR = ROOT / "results" / "robustness_clip_subset"
SUBSET_N, SEED = 2000, 42

FIELDS = ["distortion", "level", "level_label",
          "resnet_full_accuracy", "resnet_full_drop_pp", "resnet_full_roc_auc",
          "resnet_subset_accuracy", "resnet_subset_drop_pp", "resnet_subset_roc_auc",
          "resnet_subset_real_acc", "resnet_subset_fake_acc",
          "clip_subset_accuracy", "clip_subset_drop_pp", "clip_subset_roc_auc",
          "clip_subset_real_acc", "clip_subset_fake_acc", "subset_images"]


def read_preds(path):
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    return (np.array([int(r["row"]) for r in rows]), np.array([int(r["label"]) for r in rows]),
            np.array([int(r["pred_label"]) for r in rows]), np.array([float(r["p_fake"]) for r in rows]))


def metrics(y, yhat, p):
    return {"acc": float((y == yhat).mean()), "auc": float(roc_auc_score(y, p)),
            "real": float((yhat[y == 0] == 0).mean()), "fake": float((yhat[y == 1] == 1).mean())}


def load_results(path, model, status):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["model"] == model and r["status"] == status]


def main():
    full_rows = ev.load_test_rows(ROOT / "splits" / "test.csv", check_files=False)
    subset = ev.subsample(full_rows, SUBSET_N, SEED)
    pos = {r["path"]: i for i, r in enumerate(full_rows)}
    idx = np.array([pos[r["path"]] for r in subset])
    sub_fp = ev.rows_fingerprint(subset)
    print(f"subset: {len(subset):,} of {len(full_rows):,} test images, fingerprint {sub_fp[:12]}")

    res_rows = load_results(FULL_DIR / "robustness_evaluation.csv", "resnet50", "evaluated")
    clip_rows = load_results(CLIP_DIR / "robustness_evaluation.csv", "clip_linear", "smoke")
    if not clip_rows:
        sys.exit("no CLIP subset results yet (see the docstring for the command)")
    bad = {r["test_fingerprint"] for r in clip_rows} - {sub_fp}
    if bad:
        sys.exit(f"CLIP results are for a different subset ({bad}); rerun with --limit {SUBSET_N} --seed {SEED}")

    def key(r):
        return (r["distortion"], r["level"])

    clip_by = {key(r): r for r in clip_rows}
    out, base = [], {}
    for r in sorted(res_rows, key=rb.order_key):
        k = key(r)
        # match the CSV's level string back to #14's own level value (int for jpeg/resize, float for crop)
        level = next(lv for lv in rb.DEFAULT_LEVELS[r["distortion"]]
                     if rb.level_str(r["distortion"], lv) == r["level"])
        rp = rb.pred_path(FULL_DIR / "robustness_predictions", "resnet50", r["distortion"], level)
        rows_i, y, yhat, p = read_preds(rp)
        if len(rows_i) != len(full_rows) or not np.array_equal(rows_i, np.arange(len(full_rows))):
            sys.exit(f"{rp.name}: rows don't line up with test.csv")
        rs = metrics(y[idx], yhat[idx], p[idx])
        assert np.array_equal(y[idx], [s["label"] for s in subset])

        entry = dict.fromkeys(FIELDS, "")
        entry.update(distortion=r["distortion"], level=r["level"], level_label=r["level_label"],
                     resnet_full_accuracy=r["accuracy"], resnet_full_drop_pp=r["accuracy_drop_pp"],
                     resnet_full_roc_auc=r["roc_auc"],
                     resnet_subset_accuracy=round(rs["acc"], 6), resnet_subset_roc_auc=round(rs["auc"], 6),
                     resnet_subset_real_acc=round(rs["real"], 6), resnet_subset_fake_acc=round(rs["fake"], 6),
                     subset_images=len(subset))
        if r["distortion"] == "clean":
            base["resnet"] = rs["acc"]
        entry["resnet_subset_drop_pp"] = round((base["resnet"] - rs["acc"]) * 100, 2)

        c = clip_by.get(k)
        if c:
            cp = rb.pred_path(CLIP_DIR / "robustness_predictions", "clip_linear", r["distortion"], level)
            _, cy, cyhat, cpf = read_preds(cp)
            cm = metrics(cy, cyhat, cpf)
            if abs(cm["acc"] - float(c["accuracy"])) > 1e-5:
                sys.exit(f"{cp.name}: recomputed accuracy {cm['acc']} != CSV {c['accuracy']}")
            if r["distortion"] == "clean":
                base["clip"] = cm["acc"]
            entry.update(clip_subset_accuracy=round(cm["acc"], 6), clip_subset_roc_auc=round(cm["auc"], 6),
                         clip_subset_drop_pp=round((base["clip"] - cm["acc"]) * 100, 2),
                         clip_subset_real_acc=round(cm["real"], 6), clip_subset_fake_acc=round(cm["fake"], 6))
        out.append(entry)

    ev.write_csv(ROOT / "results" / "robustness_summary.csv", FIELDS, out)
    print(f"\n{'setting':18s} {'ResNet full':>11s} {'ResNet sub':>10s} {'CLIP sub':>9s}   (accuracy, drop pp)")
    for e in out:
        cl = (f"{float(e['clip_subset_accuracy']) * 100:5.1f} {float(e['clip_subset_drop_pp']):+5.1f}"
              if e["clip_subset_accuracy"] != "" else "  pending")
        print(f"{e['distortion'] + ' ' + e['level_label']:18s} "
              f"{float(e['resnet_full_accuracy']) * 100:5.1f} {float(e['resnet_full_drop_pp']):+5.1f} "
              f"{float(e['resnet_subset_accuracy']) * 100:5.1f} {float(e['resnet_subset_drop_pp']):+5.1f}  {cl}")
    chart(out)


def chart(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [e for e in out if e["distortion"] != "clean" and e["clip_subset_accuracy"] != ""]
    if not rows:
        return
    labels = [f"{e['distortion']}\n{e['level_label']}" for e in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(x - 0.2, [float(e["resnet_subset_drop_pp"]) for e in rows], 0.4,
           label="ResNet-50", color="#4292c6")
    ax.bar(x + 0.2, [float(e["clip_subset_drop_pp"]) for e in rows], 0.4,
           label="CLIP ViT-L/14 + linear", color="#d94801")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Accuracy drop vs clean (pp)")
    ax.set_title(f"Robustness: accuracy drop per distortion (same {SUBSET_N:,} test images for both models)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    p = ROOT / "results" / "robustness_comparison.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"\nwrote results/robustness_summary.csv, {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
