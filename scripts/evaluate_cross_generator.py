"""Cross-generator test: both models on the held-out Midjourney images (issue #15).

Neither model saw a single Midjourney image in training (issue #2 held it out),
so this measures how well each detector generalizes to a generator it has never
seen, which is the main question of the project. The accuracy here is compared
against the same model's in-distribution numbers from issue #13.

Eval sets:
    holdout        splits/cross_generator_test.csv, the official 500-image holdout
                   (250 real / 250 fake), same as everyone else uses
    holdout_full   every Midjourney image we downloaded (3000 real / 3000 fake),
                   minus anything that overlaps train/val/test by path, MD5 or
                   ImageNet source id. Superset of `holdout`, just less noisy
                   (+-1.3 pp at 50% instead of +-4.4 pp, 95% CI)
    holdout_jpeg   the official holdout with *every* image re-saved as JPEG q95.
                   GenImage reals are JPEG and fakes are PNG, so a model could
                   be spotting the file format instead of the generator. If the
                   accuracy collapses here, that's what it was doing.

In-distribution reference (from issue #13's predictions file):
    in_dist        all of splits/test.csv (18,148 images, ~99% CIFAKE)
    in_dist_genimage   only the GenImage part of test.csv (BigGAN + SD 1.4, 148
                   images). Closer to Midjourney in resolution and real-image
                   source, so it's the fairer reference for the "drop".

Drops: drop_pp = (reference accuracy - holdout accuracy) * 100, positive = worse.

A model whose checkpoint is missing is recorded as "blocked" with no numbers.
Finished (model, set) rows are skipped on re-runs, so it can be interrupted and
resumed, and running it later with the other checkpoint just adds its rows.

Outputs:
    results/cross_generator_evaluation.csv          one row per (model, eval set)
    results/cross_generator_predictions/*.csv.gz    per-image predictions
    results/cross_generator_accuracy.png            in-distribution vs holdout chart

Usage:
    python scripts/evaluate_cross_generator.py                        # both models, all sets
    python scripts/evaluate_cross_generator.py --models clip_linear
    python scripts/evaluate_cross_generator.py --sets holdout holdout_jpeg
    python scripts/evaluate_cross_generator.py --charts-only
    python scripts/evaluate_cross_generator.py --limit 64 --results-dir /tmp/xgen_smoke   # smoke test
"""

import argparse
import csv
import gzip
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_in_distribution as ev  # noqa: E402  (issue #13: loaders, metrics)
import evaluate_robustness as rb  # noqa: E402  (issue #14: predict with a distortion, JPEG)
from models.dataset import get_device, read_index  # noqa: E402

HELD_OUT = "midjourney"
SETS = ("holdout", "holdout_full", "holdout_jpeg")
SET_NOTES = {
    "holdout": "official issue #2 holdout (splits/cross_generator_test.csv)",
    "holdout_full": "all downloaded Midjourney images with no overlap with train/val/test",
    "holdout_jpeg": "official holdout, every image re-encoded as JPEG q95 (format control)",
}

FIELDS = ["model", "eval_set", "status", "num_images", "real_images", "fake_images",
          "accuracy", "roc_auc", "real_accuracy", "fake_accuracy",
          "in_dist_accuracy", "in_dist_roc_auc", "drop_vs_in_dist_pp",
          "in_dist_genimage_accuracy", "in_dist_genimage_images", "drop_vs_genimage_pp",
          "checkpoint", "checkpoint_md5", "set_fingerprint", "device", "elapsed_s", "notes"]
PRED_FIELDS = ["image_path", "label", "pred_label", "p_fake"]


# ---------------------------------------------------------------- eval sets

def check_holdout_rows(rows, name):
    gens = Counter(r.get("generator") for r in rows)
    if set(gens) != {HELD_OUT}:
        raise ValueError(f"{name}: expected only {HELD_OUT} images, got {dict(gens)}")
    labels = Counter(r["label"] for r in rows)
    if set(labels) != {0, 1}:
        raise ValueError(f"{name}: needs both real and fake images, got {dict(labels)}")
    missing = [r["path"] for r in rows if not Path(r["path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{name}: {len(missing)} images missing, e.g. {ev.rel(missing[0])} "
                                "(run scripts/download_genimage.py, see README)")
    return rows


def load_official_holdout(splits_dir):
    rows = read_index(splits_dir / "cross_generator_test.csv")
    return check_holdout_rows(sorted(rows, key=lambda r: r["path"]), "holdout")


def load_full_holdout(splits_dir, genimage_index):
    """Every downloaded Midjourney image that can't leak into training.
    Drops anything sharing a path, file MD5 or ImageNet source id with
    train/val/test, or listed in splits/excluded.csv."""
    seen_paths, seen_md5, seen_src = set(), set(), set()
    for name in ("train", "val", "test", "excluded"):
        p = splits_dir / f"{name}.csv"
        if not p.exists():
            continue
        for r in read_index(p):
            seen_paths.add(ev.rel(r["path"]))
            if r.get("md5"):
                seen_md5.add(r["md5"])
            if r.get("source_dataset") == "genimage" and r.get("source_id"):
                seen_src.add(r["source_id"])

    rows, dropped = [], Counter()
    for r in read_index(genimage_index):
        if r.get("generator") != HELD_OUT:
            continue
        if ev.rel(r["path"]) in seen_paths:
            dropped["path in train/val/test"] += 1
            continue
        if r.get("source_name") in seen_src:
            dropped["ImageNet source id in train/val/test"] += 1
            continue
        if Path(r["path"]).exists() and ev.file_md5(r["path"]) in seen_md5:
            dropped["identical file in train/val/test"] += 1
            continue
        rows.append({"path": r["path"], "label": r["label"], "generator": HELD_OUT,
                     "source_dataset": "genimage"})
    if dropped:
        print(f"  holdout_full: dropped {sum(dropped.values())} overlapping images {dict(dropped)}")
    return check_holdout_rows(sorted(rows, key=lambda r: r["path"]), "holdout_full")


def build_sets(args):
    official = load_official_holdout(args.splits_dir)
    sets = {}
    for name in args.sets:
        if name == "holdout":
            sets[name] = (official, None)
        elif name == "holdout_jpeg":
            sets[name] = (official, rb.JPEGCompress(95))
        elif name == "holdout_full":
            full = load_full_holdout(args.splits_dir, args.genimage_index)
            missing = {ev.rel(r["path"]) for r in official} - {ev.rel(r["path"]) for r in full}
            if missing:
                raise ValueError(f"holdout_full is missing {len(missing)} official holdout images")
            sets[name] = (full, None)
    if args.limit:
        sets = {k: (ev.subsample(rows, args.limit, args.seed), d) for k, (rows, d) in sets.items()}
    return sets


# ---------------------------------------------------------------- in-distribution reference

def in_dist_reference(model, results_dir, splits_dir, expected_checkpoint_md5=None):
    """Accuracy on all of test.csv and on its GenImage part, recomputed from
    issue #13's saved per-image predictions. None if the model wasn't evaluated."""
    preds_csv = results_dir / "in_distribution_predictions.csv"
    summary_csv = results_dir / "in_distribution_evaluation.csv"
    if not preds_csv.exists() or not summary_csv.exists():
        return None
    with open(summary_csv) as f:
        summ = next((r for r in csv.DictReader(f)
                     if r["model"] == model and r["status"] == "evaluated"), None)
    if summ is None:
        return None
    if expected_checkpoint_md5 is not None and summ.get("checkpoint_md5") != expected_checkpoint_md5:
        return None  # Never compare a new deployment run against another checkpoint.
    source = {ev.rel(r["path"]): r.get("source_dataset") for r in read_index(splits_dir / "test.csv")}
    y, yhat, is_gi = [], [], []
    with open(preds_csv) as f:
        for r in csv.DictReader(f):
            if r["model"] != model:
                continue
            y.append(int(r["label"]))
            yhat.append(int(r["pred_label"]))
            is_gi.append(source.get(r["image_path"]) == "genimage")
    y, yhat, is_gi = np.array(y), np.array(yhat), np.array(is_gi)
    if len(y) != int(summ["test_images"]):
        raise ValueError(f"{preds_csv.name} has {len(y)} {model} rows, summary says {summ['test_images']}")
    acc = float((y == yhat).mean())
    if abs(acc - float(summ["accuracy"])) > 1e-5:
        raise ValueError(f"{model}: predictions give accuracy {acc:.6f}, summary says {summ['accuracy']}")
    return {"accuracy": acc, "roc_auc": float(summ["roc_auc"]),
            "genimage_accuracy": float((y[is_gi] == yhat[is_gi]).mean()) if is_gi.any() else None,
            "genimage_images": int(is_gi.sum())}


# ---------------------------------------------------------------- results I/O

def read_results(path):
    if not path.exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if rows and list(rows[0]) != FIELDS:
        raise ValueError(f"{path} has unexpected columns; move it aside to start over")
    return rows


def upsert(rows, new):
    order = {m: i for i, m in enumerate(ev.MODELS)}
    rows = [r for r in rows if (r["model"], r["eval_set"]) != (new["model"], new["eval_set"])] + [new]
    return sorted(rows, key=lambda r: (order.get(r["model"], 99), SETS.index(r["eval_set"])))


def write_predictions(path, rows, y, yhat, p):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(PRED_FIELDS)
        w.writerows((ev.rel(r["path"]), int(a), int(b), f"{c:.9g}")
                    for r, a, b, c in zip(rows, y, yhat, p))
    tmp.replace(path)


def pct(x):
    return round(x * 100, 2)


# ---------------------------------------------------------------- chart

def make_chart(results_csv, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in read_results(results_csv) if r["status"] in ("evaluated", "smoke")]
    models = [m for m in ev.MODELS if any(r["model"] == m for r in rows)]
    if not models:
        print("no results to chart")
        return None
    bars = [("in-dist (all test)", "in_dist_accuracy", None, "#9ecae1"),
            ("in-dist (GenImage only)", "in_dist_genimage_accuracy", None, "#4292c6"),
            ("Midjourney holdout", "accuracy", "holdout", "#fd8d3c"),
            ("Midjourney holdout (full)", "accuracy", "holdout_full", "#d94801"),
            ("holdout, all JPEG", "accuracy", "holdout_jpeg", "#7f2704")]
    names = {"resnet50": "ResNet-50 (fine-tuned)", "clip_linear": "CLIP ViT-L/14 + linear"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.8 / len(bars)
    for i, (label, field, eset, color) in enumerate(bars):
        xs, ys = [], []
        for j, m in enumerate(models):
            src = next((r for r in rows if r["model"] == m and (eset is None or r["eval_set"] == eset)
                        and r.get(field) not in ("", None)), None)
            if src:
                xs.append(j + (i - (len(bars) - 1) / 2) * width)
                ys.append(float(src[field]) * 100)
        if xs:
            ax.bar(xs, ys, width, label=label, color=color)
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.8, f"{y:.1f}", ha="center", fontsize=7.5)
    ax.axhline(50, ls=":", color="gray", lw=1)
    ax.text(-0.42, 51, "chance (50%)", fontsize=8, color="gray", ha="left")
    ax.set_xticks(range(len(models)), [names.get(m, m) for m in models])
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("Cross-generator test: in-distribution vs unseen Midjourney images")
    ax.legend(fontsize=8, loc="upper center", ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", choices=ev.MODELS, default=list(ev.MODELS))
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--resnet-checkpoint", type=Path, default=ROOT / "checkpoints" / "resnet50_best.pth")
    ap.add_argument("--clip-checkpoint", type=Path, default=ROOT / "checkpoints" / "clip_linear_best.pth")
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "splits")
    ap.add_argument("--genimage-index", type=Path, default=ROOT / "data" / "genimage" / "index.csv")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--reference-results-dir", type=Path, help="in-distribution results for this exact checkpoint; defaults to --results-dir")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--limit", type=int, help="seeded class-balanced subset per set (smoke tests only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="re-run sets that already have results")
    ap.add_argument("--charts-only", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = args.results_dir
    results_csv = out / "cross_generator_evaluation.csv"
    if args.charts_only:
        print(f"wrote {make_chart(results_csv, out / 'cross_generator_accuracy.png')}")
        return 0

    torch.manual_seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    print(f"device: {device}   torch {torch.__version__}")
    sets = build_sets(args)
    for name, (rows, _) in sets.items():
        n_real = sum(r["label"] == 0 for r in rows)
        print(f"  {name:13s} {len(rows):5,} images ({n_real:,} real / {len(rows) - n_real:,} fake)"
              + ("  [SMOKE SUBSET]" if args.limit else ""))

    results = read_results(results_csv)
    ckpt_paths = {"resnet50": args.resnet_checkpoint, "clip_linear": args.clip_checkpoint}
    # Keep recreated runs separate from historical benchmark checkpoints.
    ref_dir = args.reference_results_dir or out

    for name in args.models:
        path = ckpt_paths[name]
        print(f"\n== {name}: {ev.rel(path)}")
        try:
            model, _ = ev.LOADERS[name](path, device)
        except ev.CheckpointError as e:
            print(f"  BLOCKED: {e}")
            for s in sets:
                if any(r["model"] == name and r["eval_set"] == s and r["status"] == "evaluated"
                       for r in results):
                    continue  # keep earlier real results instead of overwriting them
                entry = dict.fromkeys(FIELDS, "")
                entry.update(model=name, eval_set=s, status="blocked", checkpoint=ev.rel(path),
                             device=str(device), notes=str(e))
                results = upsert(results, entry)
            ev.write_csv(results_csv, FIELDS, results)
            continue
        md5 = ev.file_md5(path)
        ref = in_dist_reference(name, ref_dir, args.splits_dir, expected_checkpoint_md5=md5)
        if ref is None:
            print("  note: no matching-checkpoint in-distribution result in the reference directory; drops left empty")

        for s, (rows, distortion) in sets.items():
            fp = ev.rows_fingerprint(rows)
            done = next((r for r in results if r["model"] == name and r["eval_set"] == s
                         and r["status"] == "evaluated" and r["checkpoint_md5"] == md5
                         and r["set_fingerprint"] == fp), None)
            if done and not args.force:
                print(f"  {s}: already done (accuracy {float(done['accuracy']):.4f}), skipping")
                continue
            print(f"  {s}: {len(rows):,} images")
            t0 = time.time()
            prep = ev.PREPROCESS[name]
            y, yhat, p = rb.predict(model, rows, prep, device, distortion or rb.Identity(),
                                    args.batch_size, args.workers, log_every=25)
            m = ev.compute_metrics(y, p, yhat)
            entry = dict.fromkeys(FIELDS, "")
            entry.update(
                model=name, eval_set=s, status="smoke" if args.limit else "evaluated",
                num_images=len(y), real_images=int((y == 0).sum()), fake_images=int((y == 1).sum()),
                accuracy=round(m["accuracy"], 6), roc_auc=round(m["roc_auc"], 6),
                real_accuracy=round(float((yhat[y == 0] == 0).mean()), 6),
                fake_accuracy=round(float((yhat[y == 1] == 1).mean()), 6),
                checkpoint=ev.rel(path), checkpoint_md5=md5, set_fingerprint=fp, device=str(device),
                elapsed_s=round(time.time() - t0), notes=SET_NOTES[s])
            if ref:
                entry.update(in_dist_accuracy=round(ref["accuracy"], 6),
                             in_dist_roc_auc=round(ref["roc_auc"], 6),
                             drop_vs_in_dist_pp=pct(ref["accuracy"] - m["accuracy"]))
                if ref["genimage_accuracy"] is not None:
                    entry.update(in_dist_genimage_accuracy=round(ref["genimage_accuracy"], 6),
                                 in_dist_genimage_images=ref["genimage_images"],
                                 drop_vs_genimage_pp=pct(ref["genimage_accuracy"] - m["accuracy"]))
            print(f"    accuracy {m['accuracy']:.4f}  ROC-AUC {m['roc_auc']:.4f}  "
                  f"real {float(entry['real_accuracy']):.4f}  fake {float(entry['fake_accuracy']):.4f}"
                  + (f"  drop vs in-dist {entry['drop_vs_in_dist_pp']:+.2f} pp" if ref else ""))
            tag = s + ("_smoke" if args.limit else "")
            write_predictions(out / "cross_generator_predictions" / f"{name}_{tag}.csv.gz", rows, y, yhat, p)
            results = upsert(results, entry)
            ev.write_csv(results_csv, FIELDS, results)  # save after every set (resumable)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    chart = make_chart(results_csv, out / "cross_generator_accuracy.png")
    print(f"\nwrote {ev.rel(results_csv)}" + (f", {ev.rel(chart)}" if chart else ""))
    blocked = sorted({r["model"] for r in results if r["status"] == "blocked"})
    if blocked:
        print(f"NOT EVALUATED: {', '.join(blocked)} (checkpoint missing, see notes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
