"""Subgroup accuracy check (issue #22).

Two parts:

1. Label audit. Reads the header of every dataset manifest / index in the repo
   and looks for demographic subgroup columns (age, gender, skin tone, ...).
   It also records whether any face data (FaceForensics++) is in the manifests.
   Nothing is ever inferred from image content: a subgroup only counts if a
   real column with that information exists.

2. Available-group accuracy. Demographic labels are not available, so the
   accuracy breakdown uses the non-demographic groups that *are* recorded in
   splits/test.csv: source dataset / generator and the true class (real vs fake).
   It reuses the saved ResNet-50 test predictions from issue #13
   (results/in_distribution_predictions.csv) instead of re-running the model,
   and checks that those predictions cover exactly the rows of splits/test.csv
   and still reproduce the saved overall accuracy / ROC-AUC.

Outputs:
    results/subgroup_label_audit.csv   one row per manifest: columns, demographic columns found
    results/subgroup_accuracy.csv      one row per (model, grouping, group)

Usage:
    python scripts/evaluate_subgroups.py
    python scripts/evaluate_subgroups.py --models resnet50 --results-dir /tmp/sub
"""

import argparse
import csv
import importlib.util
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse the issue #13 evaluation helpers (manifest checks, metrics, fingerprint).
_spec = importlib.util.spec_from_file_location("evaluate_in_distribution",
                                               ROOT / "scripts" / "evaluate_in_distribution.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

# Column-name tokens that would indicate a demographic subgroup label.
DEMOGRAPHIC_TOKENS = {"age", "gender", "sex", "race", "ethnicity", "ethnic", "skin",
                      "skintone", "fitzpatrick", "demographic", "demographics"}
FACE_SOURCES = {"ffpp", "faceforensics", "faceforensics++"}

DEFAULT_MANIFESTS = [
    "splits/train.csv", "splits/val.csv", "splits/test.csv",
    "splits/cross_generator_test.csv", "splits/excluded.csv",
    "data/genimage/index.csv", "data/ffpp/index.csv",
]

AUDIT_FIELDS = ["manifest", "present", "rows", "columns", "demographic_columns",
                "face_rows", "notes"]
ACC_FIELDS = ["model", "grouping", "group", "n", "n_real", "n_fake", "n_correct", "accuracy",
              "ci95_low", "ci95_high", "ci95_halfwidth", "real_accuracy", "false_positive_rate",
              "fake_recall", "roc_auc", "diff_vs_overall_pp", "fisher_p_vs_rest", "small_group",
              "test_fingerprint"]

# Flag a group as small when it has fewer than SMALL_N images or its 95% CI on
# accuracy is wider than +/- 5 points (a group at 100% can have a narrow-looking
# CI and still be tiny, so both rules are needed).
SMALL_N = 100
SMALL_HALFWIDTH = 0.05


# ---------------------------------------------------------------- label audit

def demographic_columns(columns):
    """Columns whose name contains a demographic token (split on _ - space, case-insensitive)."""
    found = []
    for c in columns:
        tokens = set(re.split(r"[_\-\s]+", c.strip().lower()))
        if tokens & DEMOGRAPHIC_TOKENS or c.strip().lower() in DEMOGRAPHIC_TOKENS:
            found.append(c)
    return found


def audit_manifest(path):
    path = Path(path)
    name = ev.rel(path)
    if not path.exists():
        return {"manifest": name, "present": False, "rows": "", "columns": "",
                "demographic_columns": "", "face_rows": "", "notes": "file not present locally"}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        face = rows = 0
        for r in reader:
            rows += 1
            src = (r.get("source_dataset") or "").strip().lower()
            if src in FACE_SOURCES or "ffpp" in (r.get("image_path") or r.get("path") or ""):
                face += 1
    if "ffpp" in name:  # the FF++ frame index is face data by definition
        face = rows
    return {"manifest": name, "present": True, "rows": rows, "columns": ";".join(columns),
            "demographic_columns": ";".join(demographic_columns(columns)),
            "face_rows": face, "notes": ""}


def audit_labels(manifests):
    return [audit_manifest(ROOT / m if not Path(m).is_absolute() else m) for m in manifests]


# ---------------------------------------------------------------- statistics

def wilson_ci(k, n, z=1.959964):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def fisher_p(k1, n1, k2, n2):
    """Two-sided Fisher exact test on correct/incorrect counts, or '' if scipy is unavailable."""
    if n1 == 0 or n2 == 0:
        return ""
    try:
        from scipy.stats import fisher_exact
    except ImportError:
        return ""
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def group_stats(y_true, y_pred, p_fake, overall_acc, rest=None):
    """Accuracy, CI, per-class rates and (if both classes) ROC-AUC for one group.
    rest = (n_correct, n) of everything outside the group, for the Fisher test."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)
    k = int((y_true == y_pred).sum())
    real, fake = y_true == 0, y_true == 1
    lo, hi = wilson_ci(k, n)
    acc = k / n
    out = {
        "n": n, "n_real": int(real.sum()), "n_fake": int(fake.sum()), "n_correct": k,
        "accuracy": acc, "ci95_low": lo, "ci95_high": hi, "ci95_halfwidth": (hi - lo) / 2,
        "real_accuracy": float((y_pred[real] == 0).mean()) if real.any() else "",
        "false_positive_rate": float((y_pred[real] == 1).mean()) if real.any() else "",
        "fake_recall": float((y_pred[fake] == 1).mean()) if fake.any() else "",
        "roc_auc": "",
        "diff_vs_overall_pp": 100 * (acc - overall_acc),
        "fisher_p_vs_rest": fisher_p(k, n, *rest) if rest else "",
        "small_group": n < SMALL_N or (hi - lo) / 2 > SMALL_HALFWIDTH,
    }
    if real.any() and fake.any():
        out["roc_auc"] = ev.compute_metrics(y_true, p_fake, y_pred)["roc_auc"]
    return out


# ---------------------------------------------------------------- predictions

def load_predictions(pred_csv, model, test_rows):
    """Saved predictions for one model, aligned to the test manifest order.
    Fails if the image set or labels differ from splits/test.csv."""
    preds = {}
    with open(pred_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] != model:
                continue
            key = r["image_path"]
            if key in preds:
                raise ValueError(f"duplicate prediction for {key} ({model})")
            preds[key] = r
    if not preds:
        raise ValueError(f"no predictions for model '{model}' in {pred_csv}")
    keys = [ev.rel(r["path"]) for r in test_rows]
    missing = [k for k in keys if k not in preds]
    extra = set(preds) - set(keys)
    if missing or extra:
        raise ValueError(f"predictions do not match the test manifest: "
                         f"{len(missing)} missing, {len(extra)} extra")
    y_true, y_pred, p_fake = [], [], []
    for r, k in zip(test_rows, keys):
        p = preds[k]
        if int(p["label"]) != r["label"]:
            raise ValueError(f"label mismatch for {k}: manifest {r['label']}, predictions {p['label']}")
        y_true.append(r["label"])
        y_pred.append(int(p["pred_label"]))
        p_fake.append(float(p["p_fake"]))
    return np.array(y_true), np.array(y_pred), np.array(p_fake)


def saved_summary(summary_csv, model):
    if not Path(summary_csv).exists():
        return None
    with open(summary_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["status"] == "evaluated":
                return r
    return None


GROUPINGS = {
    "overall": lambda r: "all",
    "source": lambda r: f"{r.get('source_dataset', '?')}/{r.get('generator', '?')}",
    "class": lambda r: "real" if r["label"] == 0 else "fake",
    "source_x_class": lambda r: (f"{r.get('source_dataset', '?')}/{r.get('generator', '?')}/"
                                 + ("real" if r["label"] == 0 else "fake")),
}


def subgroup_table(model, rows, y_true, y_pred, p_fake, fingerprint):
    correct = (y_true == y_pred)
    overall_acc = float(correct.mean())
    total_k, total_n = int(correct.sum()), len(correct)
    out = []
    for grouping, key_fn in GROUPINGS.items():
        idx = defaultdict(list)
        for i, r in enumerate(rows):
            idx[key_fn(r)].append(i)
        for group in sorted(idx):
            ii = np.array(idx[group])
            k = int(correct[ii].sum())
            rest = None if grouping == "overall" else (total_k - k, total_n - len(ii))
            s = group_stats(y_true[ii], y_pred[ii], p_fake[ii], overall_acc, rest)
            out.append({"model": model, "grouping": grouping, "group": group, **s,
                        "test_fingerprint": fingerprint})
    return out


# ---------------------------------------------------------------- output

def _fmt(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.6f}" if math.isfinite(v) else ""
    return v


def write_rows(path, fields, rows):
    ev.write_csv(Path(path), fields, [{k: _fmt(r.get(k, "")) for k in fields} for r in rows])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-csv", type=Path, default=ROOT / "splits" / "test.csv")
    ap.add_argument("--predictions", type=Path,
                    default=ROOT / "results" / "in_distribution_predictions.csv")
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "in_distribution_evaluation.csv",
                    help="issue #13 summary, used to confirm the predictions are the evaluated ones")
    ap.add_argument("--models", nargs="+", default=list(ev.MODELS))
    ap.add_argument("--manifests", nargs="+", default=DEFAULT_MANIFESTS)
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--no-file-check", action="store_true", help="don't require the test images on disk")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    audit = audit_labels(args.manifests)
    write_rows(args.results_dir / "subgroup_label_audit.csv", AUDIT_FIELDS, audit)
    print("Subgroup label audit")
    for a in audit:
        print(f"  {a['manifest']:36s} present={a['present']!s:5s} rows={a['rows']!s:>6} "
              f"demographic_columns=[{a['demographic_columns']}] face_rows={a['face_rows']}")
    demo = [a for a in audit if a["demographic_columns"]]
    faces = sum(int(a["face_rows"] or 0) for a in audit)
    print(f"  -> demographic columns found: {'yes' if demo else 'NONE'}; face rows in manifests: {faces}")

    rows = ev.load_test_rows(args.test_csv, check_files=not args.no_file_check)
    fingerprint = ev.rows_fingerprint(rows)
    table = []
    for model in args.models:
        saved = saved_summary(args.summary, model)
        if saved is None:
            print(f"\n{model}: no evaluated predictions (issue #13 status not 'evaluated'), skipped")
            continue
        if saved["test_fingerprint"] != fingerprint:
            raise ValueError(f"{model}: test fingerprint {fingerprint} differs from the issue #13 "
                             f"run ({saved['test_fingerprint']}); the test set has changed")
        y, yhat, p = load_predictions(args.predictions, model, rows)
        m = ev.compute_metrics(y, p, yhat)
        for name in ("accuracy", "roc_auc"):
            if abs(m[name] - float(saved[name])) > 1e-6:
                raise ValueError(f"{model}: recomputed {name} {m[name]:.6f} != saved {saved[name]}")
        print(f"\n{model}: predictions match issue #13 (accuracy {m['accuracy']:.6f}, "
              f"ROC-AUC {m['roc_auc']:.6f}, {len(y)} images)")
        part = subgroup_table(model, rows, y, yhat, p, fingerprint)
        table += part
        print(f"  {'grouping':15s} {'group':28s} {'n':>6s} {'acc':>7s} {'95% CI':>17s} {'FPR':>6s} "
              f"{'recall':>6s} {'diff pp':>8s}")
        for s in part:
            fpr = "-" if s["false_positive_rate"] == "" else f"{s['false_positive_rate']:.3f}"
            rec = "-" if s["fake_recall"] == "" else f"{s['fake_recall']:.3f}"
            print(f"  {s['grouping']:15s} {s['group']:28s} {s['n']:6d} {s['accuracy']:7.4f} "
                  f"[{s['ci95_low']:.4f}, {s['ci95_high']:.4f}] {fpr:>6s} {rec:>6s} "
                  f"{s['diff_vs_overall_pp']:+8.2f}{'  (small)' if s['small_group'] else ''}")
    write_rows(args.results_dir / "subgroup_accuracy.csv", ACC_FIELDS, table)
    print(f"\nwrote {ev.rel(args.results_dir / 'subgroup_label_audit.csv')} and "
          f"{ev.rel(args.results_dir / 'subgroup_accuracy.csv')}")


if __name__ == "__main__":
    main()
