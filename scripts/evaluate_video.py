"""Compare mean/top-k pooling on labelled validation or test videos (#18).

Input CSV: video_id,source_video,label,split plus either video_path,
frame_path, or p_fake (one row per sampled frame). The frame manifest emitted
by extract_ffpp_frames.py is also accepted when a split column is added.

Select a pooling method on validation data only:
  python scripts/evaluate_video.py --manifest video_val.csv --split val --select
Apply that frozen choice on independent test sources:
  python scripts/evaluate_video.py --manifest video_test.csv --split test \
      --selection results/video_evaluation/selection.json

No dataset is downloaded and no unmeasured video accuracy is invented here.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import Predictor
from app.uploads import decode_image, score_video
from app.video import pool_scores


def video_id(row):
    if row.get("video_id"):
        return row["video_id"]
    if row.get("video"):
        return "/".join(filter(None, (row.get("generator"), row["video"])))
    raise ValueError("Each row needs video_id (or generator + video)")


def read_manifest(path, split):
    with Path(path).open(newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("Video manifest is empty")
    sources = defaultdict(set)
    videos = defaultdict(set)
    for row in rows:
        if row.get("split") not in {"train", "val", "test"}:
            raise ValueError("Each row needs an explicit train, val or test split")
        identity = video_id(row)
        if row.get("label") not in {"0", "1"}:
            raise ValueError("Video labels must be 0=real or 1=fake")
        if not row.get("source_video"):
            raise ValueError("Each row needs source_video for original/manipulated leakage checks")
        row["video_id"] = identity
        sources[row["source_video"]].add(row["split"])
        videos[identity].add((row["split"], row["label"]))
    if any(len(values) != 1 for values in sources.values()):
        raise ValueError("A source_video crosses split boundaries")
    if any(len(values) != 1 for values in videos.values()):
        raise ValueError("A video has conflicting labels or splits")
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"No {split} rows in manifest")
    return selected


def collect_scores(rows, root, predictor=None):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["video_id"]].append(row)
    collected = []
    for identity, group in sorted(grouped.items()):
        sample = group[0]
        if sample.get("video_path"):
            if len(group) != 1:
                raise ValueError("A video_path must appear once per video_id")
            if predictor is None:
                raise ValueError("Video files require a loaded model")
            scores, _ = score_video((root / sample["video_path"]).read_bytes(), predictor)
        elif sample.get("p_fake") not in (None, ""):
            scores = [float(row["p_fake"]) for row in group]
        else:
            if predictor is None:
                raise ValueError("Frame files require a loaded model")
            paths = [row.get("frame_path") or row.get("path") for row in group]
            if any(not path for path in paths) or len(set(paths)) != len(paths):
                raise ValueError("Frame paths must be present and unique within a video")
            scores = [predictor.scores([decode_image((root / path).read_bytes())])[0] for path in paths]
        pool_scores(scores)  # Validate even if the caller later requests top-k only.
        collected.append({
            "video_id": identity, "source_video": sample["source_video"],
            "label": int(sample["label"]), "split": sample["split"], "scores": scores,
        })
    if {row["label"] for row in collected} != {0, 1}:
        raise ValueError("Evaluation requires both real and fake videos")
    return collected


def compare(collected, top_k=5):
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    labels = [row["label"] for row in collected]
    summary, predictions = [], []
    for method in ("mean", "topk"):
        scores = [pool_scores(row["scores"], method, top_k) for row in collected]
        summary.append({
            "method": method, "top_k": top_k if method == "topk" else None,
            "videos": len(labels), "accuracy": float(accuracy_score(labels, [p >= .5 for p in scores])),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        })
        predictions.extend({
            "video_id": row["video_id"], "source_video": row["source_video"],
            "label": row["label"], "split": row["split"], "method": method,
            "sampled_frames": len(row["scores"]), "p_fake": score,
        } for row, score in zip(collected, scores))
    return summary, predictions


def check_selection(selection, collected):
    if selection.get("selected_on") != "val" or selection.get("method") not in {"mean", "topk"}:
        raise ValueError("Selection must record a mean/topk method chosen on validation data")
    if selection.get("top_k") is not None:
        pool_scores([.5], "topk", selection["top_k"])
    if not selection.get("validation_sources"):
        raise ValueError("Selection lacks source identities for leakage checking")
    overlap = set(selection["validation_sources"]) & {row["source_video"] for row in collected}
    if overlap:
        raise ValueError("Evaluation sources overlap those used to select pooling")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", choices=["resnet50", "clip_linear", "demo"], default="resnet50")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--select", action="store_true", help="freeze best method by validation log-loss")
    parser.add_argument("--selection", type=Path, help="apply a previously frozen validation choice")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "video_evaluation")
    parser.add_argument("--allow-demo", action="store_true", help="synthetic plumbing only, not accuracy evidence")
    parser.add_argument("--score-model-id", help="checkpoint digest/model identity for precomputed p_fake rows")
    args = parser.parse_args(argv)
    if args.select and (args.split != "val" or args.selection):
        parser.error("--select is only allowed on validation data, without --selection")
    if args.model == "demo" and not args.allow_demo:
        parser.error("Demo scores are not evaluation results; use --allow-demo for plumbing only")
    pool_scores([.5], "topk", args.top_k)
    rows = read_manifest(args.manifest, args.split)
    selection = json.loads(args.selection.read_text()) if args.selection else None
    if selection:
        check_selection(selection, rows)
        args.top_k = selection.get("top_k") or args.top_k
    needs_model = any(row.get("p_fake") in (None, "") for row in rows)
    if not needs_model and not args.score_model_id:
        parser.error("Precomputed frame scores require --score-model-id to track model provenance")
    predictor = Predictor(args.model, args.checkpoint, args.device) if needs_model else None
    if predictor:
        predictor.load()
    model_identifier = predictor.checkpoint_sha256 if predictor else args.score_model_id
    if predictor and predictor.kind == "demo":
        model_identifier = "explicit_demo_placeholder"
    if selection and selection.get("model_identifier") != model_identifier:
        raise ValueError("Pooling selection and evaluation must use the same model/checkpoint")
    collected = collect_scores(rows, args.root, predictor)
    summary, predictions = compare(collected, args.top_k)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, values in [("summary.csv", summary), ("predictions.csv", predictions)]:
        with (args.results_dir / name).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    metadata = {
        "split": args.split, "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "model": args.model if needs_model else "provided_frame_scores",
        "checkpoint_sha256": predictor.checkpoint_sha256 if predictor else None,
        "model_identifier": model_identifier,
        "is_placeholder": bool(predictor and predictor.kind == "demo"),
        "selection": selection,
        "note": "Metrics characterize only this labelled manifest, not arbitrary videos.",
    }
    if args.select:
        best = min(summary, key=lambda row: row["log_loss"])
        selection = {
            "selected_on": "val", "criterion": "lowest_log_loss", "method": best["method"],
            # Retain the comparison candidate's k even if mean wins, so both
            # test rows use the settings compared on validation data.
            "top_k": args.top_k,
            "validation_sources": sorted({row["source_video"] for row in collected}),
            "validation_manifest_sha256": metadata["manifest_sha256"],
            "model_identifier": model_identifier,
        }
        (args.results_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    (args.results_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"summary": summary, "selected_method": selection.get("method") if selection else None}, indent=2))


if __name__ == "__main__":
    main()
