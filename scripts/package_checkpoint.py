"""Export inference-only ResNet weights and provenance without optimizer state."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.target.resolve():
        parser.error("Export to a separate file to preserve the training checkpoint")
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    if state.get("architecture") != "resnet50" or state.get("label_map") != {0: "real", 1: "fake"}:
        raise ValueError("Expected the project's trained ResNet-50 checkpoint and label order")
    deployment = {key: state[key] for key in (
        "model_state", "label_map", "architecture", "num_classes", "epoch", "metrics", "config"
    ) if key in state}
    deployment["training_checkpoint_sha256"] = sha256(args.source)
    deployment["provenance"] = (
        "Recreated deployment checkpoint trained locally on the committed splits. "
        "Not the original Kaggle checkpoint used in the team's historical benchmark tables."
    )
    args.target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(deployment, args.target)
    record = {
        "architecture": "resnet50", "checkpoint_sha256": sha256(args.target),
        "training_checkpoint_sha256": deployment["training_checkpoint_sha256"],
        "bytes": args.target.stat().st_size, "epoch": state.get("epoch"),
        "metrics": state.get("metrics"), "config": state.get("config"),
        "provenance": deployment["provenance"],
    }
    args.target.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key not in {"config", "metrics"}}, indent=2))


if __name__ == "__main__":
    main()
