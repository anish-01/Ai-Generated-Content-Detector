"""Recover the exact data named in the committed manifests before retraining.

Uses CIFAKE's authors' repository because the old Kaggle API URL returns 404.
Every recovered byte is checked against the committed MD5 manifest. No split is
regenerated and no test/holdout row is moved into training.
"""

import csv
import hashlib
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CIFAKE_SOURCE = "https://codeload.github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images/tar.gz/refs/heads/main"


def manifest_rows():
    rows = []
    for split in ("train", "val", "test", "cross_generator_test"):
        with (ROOT / "splits" / f"{split}.csv").open() as source:
            rows.extend(csv.DictReader(source))
    return rows


def mismatches(rows):
    bad = []
    for row in rows:
        path = (ROOT / row["image_path"]).resolve()
        if not path.is_relative_to((ROOT / "data").resolve()):
            raise ValueError("Manifest image must be inside the project's data directory")
        if not path.is_file() or hashlib.md5(path.read_bytes()).hexdigest() != row["md5"]:
            bad.append(row)
    return bad


def recover_cifake(rows):
    expected = {row["image_path"]: row["md5"] for row in rows}
    with tempfile.TemporaryDirectory(prefix="cifake-source-") as directory:
        archive = Path(directory) / "source.tar.gz"
        print("Downloading CIFAKE from its authors' repository...", flush=True)
        with urllib.request.urlopen(CIFAKE_SOURCE, timeout=60) as response, archive.open("wb") as target:
            while block := response.read(1024 * 1024):
                target.write(block)
        with tarfile.open(archive) as bundle:
            for member in bundle:
                parts = Path(member.name).parts
                if not member.isfile() or "DATASET" not in parts:
                    continue
                relative = Path("data/cifake", *parts[parts.index("DATASET") + 1:])
                if relative.suffix.lower() == ".jpeg":
                    relative = relative.with_suffix(".jpg")
                name = relative.as_posix()
                if name not in expected:
                    continue
                data = bundle.extractfile(member).read()
                if hashlib.md5(data).hexdigest() != expected[name]:
                    raise RuntimeError(f"CIFAKE source bytes differ from manifest: {name}")
                target = ROOT / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


def main():
    rows = manifest_rows()
    bad = mismatches(rows)
    cifake = [row for row in bad if row["source_dataset"] == "cifake"]
    if cifake:
        recover_cifake(cifake)
    if any(row["source_dataset"] == "genimage" for row in bad):
        subprocess.run([sys.executable, "scripts/download_genimage.py", "--per-class", "250"],
                       cwd=ROOT, check=True)
    remaining = mismatches(rows)
    if remaining:
        raise SystemExit(f"{len(remaining)} files still differ from the committed manifests")
    print(f"Verified {len(rows):,} images: zero missing or mismatched files. Splits unchanged.")


if __name__ == "__main__":
    main()
