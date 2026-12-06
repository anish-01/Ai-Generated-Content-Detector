"""Create a submission archive from explicit final artifacts and clean sources.

Datasets, caches, .git, virtual environments and raw team recordings are excluded.
Missing components are reported; an incomplete archive requires explicit opt-in.
"""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE_DIRECTORIES = ("app", "models", "scripts", "tests", "docs", "report", "presentation", "splits", ".github")
SOURCE_EXTENSIONS = {".py", ".js", ".mjs", ".html", ".css", ".md", ".json", ".tex", ".bib", ".sty", ".csv", ".yml", ".yaml", ".png", ".jpg", ".jpeg", ".svg"}
EXCLUDED_PARTS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".cache", "cache", ".build", "final-preview", "template-preview", "tmp", "output", "data", "features", "checkpoints", "recordings", "hf-cache", "torch-cache"}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def source_files(root, include_recordings=False, include_benchmark_predictions=False):
    for name in ("README.md", "requirements.txt", "requirements-lock.txt", ".gitignore", "Final_Presentation_Template.pptx"):
        path = root / name
        if path.is_file():
            yield path
    for directory in SOURCE_DIRECTORIES:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            parts = set(path.relative_to(root).parts)
            excluded = EXCLUDED_PARTS - ({"recordings"} if include_recordings else set())
            if parts & excluded:
                continue
            if "recordings" in parts and include_recordings:
                if path.suffix.lower() in {".mp4", ".mov", ".m4v", ".wav", ".m4a"}:
                    yield path
                continue
            if path.suffix.lower() in SOURCE_EXTENSIONS:
                yield path
    results = root / "results"
    if results.is_dir():
        for path in sorted(results.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            # Keep compact evidence and charts, not per-image/frame prediction dumps
            # or generated clips. Relevant CSV/JSON artifacts can be added explicitly.
            is_prediction = "predictions" in str(path.relative_to(results)).lower()
            if "generated_clips" in path.parts or (is_prediction and not include_benchmark_predictions):
                continue
            if path.suffix.lower() in {".csv", ".json", ".png"} or (include_benchmark_predictions and is_prediction and path.suffix.lower() == ".gz"):
                yield path


def inspect_components(args):
    components = {
        "report_pdf": args.report,
        "presentation_deck": args.slides,
        "trained_checkpoint": args.checkpoint,
        "presentation_video": args.video,
        "real_model_app_evidence": args.app_evidence,
    }
    missing, available = [], {}
    for name, path in components.items():
        if path is None or not path.is_file():
            missing.append({"component": name, "reason": "Not supplied" if path is None else f"File not found: {path}"})
        else:
            available[name] = path.resolve()
    report = available.get("report_pdf")
    if report and not report.read_bytes()[:5] == b"%PDF-":
        missing.append({"component": "report_pdf", "reason": "The supplied report is not a PDF"})
        del available["report_pdf"]
    slides = available.get("presentation_deck")
    if slides and slides.suffix.lower() not in {".pptx", ".pdf"}:
        missing.append({"component": "presentation_deck", "reason": "Supply an exported PPTX or PDF deck"})
        del available["presentation_deck"]
    if slides and slides.suffix.lower() == ".pptx":
        try:
            with zipfile.ZipFile(slides) as archive:
                if "ppt/presentation.xml" not in archive.namelist():
                    raise ValueError("Missing PowerPoint presentation content")
        except (zipfile.BadZipFile, ValueError) as error:
            missing.append({"component": "presentation_deck", "reason": f"Invalid PPTX: {error}"})
            del available["presentation_deck"]
    video = available.get("presentation_video")
    if video:
        try:
            if video.suffix.lower() not in {".mp4", ".mov"}:
                raise ValueError("Presentation video must be MP4 or MOV")
            from scripts.assemble_presentation import find_ffmpeg, probe, verify_duration
            media = probe(video, find_ffmpeg())
            verify_duration(media["duration_seconds"], 900, 1200, "Submission video")
            if not media["has_audio"] or media["size_bytes"] > 500_000_000:
                raise ValueError("Presentation video must contain narration/audio and be at most 500,000,000 bytes")
        except (ValueError, OSError) as error:
            missing.append({"component": "presentation_video", "reason": str(error)})
            del available["presentation_video"]
    evidence_path = available.get("real_model_app_evidence")
    if evidence_path:
        try:
            evidence = json.loads(evidence_path.read_text())
            if evidence.get("passed") is not True or evidence.get("health", {}).get("is_placeholder") is not False:
                raise ValueError("Evidence does not confirm a passing real-model run")
            checkpoint = available.get("trained_checkpoint")
            if checkpoint and evidence.get("checkpoint_sha256") != digest(checkpoint):
                raise ValueError("App evidence belongs to a different checkpoint file")
        except (ValueError, OSError) as error:
            missing.append({"component": "real_model_app_evidence", "reason": str(error)})
            del available["real_model_app_evidence"]
    return available, missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--slides", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--app-evidence", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "submission" / "project_submission.zip")
    parser.add_argument("--allow-incomplete", action="store_true", help="create a clearly marked handoff archive despite missing components")
    parser.add_argument("--include-recordings", action="store_true", help="explicitly include private raw team recordings")
    parser.add_argument("--include-benchmark-predictions", action="store_true", help="include the saved per-image/frame prediction CSV/GZ evidence for benchmark reproduction")
    args = parser.parse_args(argv)
    try:
        if args.output.suffix.lower() != ".zip":
            raise ValueError("Use a .zip output filename for the submission archive")
        available, missing = inspect_components(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        inventory = {"complete": not missing, "missing_components": missing,
                     "available_components": {name: path.name for name, path in available.items()},
                     "private_recordings_included": args.include_recordings,
                     "benchmark_prediction_dumps_included": args.include_benchmark_predictions,
                     "human_submission_checks": ["Review the rendered report and course page limit", "Review narration, camera presence and video media checks", "Confirm Canvas filename/format requirements and upload receipt"]}
        inventory_path = args.output.with_suffix(".components.json")
        inventory_path.write_text(json.dumps(inventory, indent=2) + "\n")
        if missing and not args.allow_incomplete:
            print(json.dumps(inventory, indent=2))
            print("Submission archive not created: supply the missing files, or use --allow-incomplete for an explicitly incomplete handoff only.", file=sys.stderr)
            return 2
        entries = {}
        for path in source_files(args.root.resolve(), args.include_recordings, args.include_benchmark_predictions):
            entries["source/" + path.relative_to(args.root.resolve()).as_posix()] = path
        names = {"report_pdf": "submission/report.pdf", "presentation_deck": "submission/presentation",
                 "trained_checkpoint": "submission/model.pth", "presentation_video": "submission/presentation.mp4",
                 "real_model_app_evidence": "submission/app_e2e.json"}
        for component, path in available.items():
            name = names[component]
            if component == "presentation_deck":
                name += path.suffix.lower()
            elif component == "presentation_video":
                name = "submission/presentation" + path.suffix.lower()
            entries[name] = path
        file_manifest = {name: {"bytes": path.stat().st_size, "sha256": digest(path)} for name, path in sorted(entries.items())}
        candidate = args.output.with_suffix(".partial.zip")
        with zipfile.ZipFile(candidate, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(entries.items()):
                compression = zipfile.ZIP_STORED if path.suffix.lower() in {".pth", ".mp4", ".mov", ".pptx", ".png", ".jpg", ".jpeg"} else zipfile.ZIP_DEFLATED
                archive.write(path, name, compress_type=compression)
            archive.writestr("SUBMISSION_STATUS.json", json.dumps(inventory, indent=2) + "\n")
            archive.writestr("FILE_MANIFEST.json", json.dumps(file_manifest, indent=2) + "\n")
        with zipfile.ZipFile(candidate) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Archive integrity check failed: {bad}")
        candidate.replace(args.output)
        print(json.dumps({"archive": str(args.output), "bytes": args.output.stat().st_size,
                          "files": len(entries), "complete": not missing,
                          "component_report": str(inventory_path)}, indent=2))
        return 0
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Submission packaging failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
