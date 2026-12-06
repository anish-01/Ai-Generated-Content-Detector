"""Submission tooling checks use disposable, synthetic media only."""

import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts import assemble_presentation as assembly
from scripts import build_submission as packaging
from scripts import render_demo_video as rendering


class ManifestTests(unittest.TestCase):
    def test_missing_recordings_are_reported_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"segments": [{"file": "a.mp4"}, {"file": "b.mp4"}]}))
            with self.assertRaises(ValueError) as caught:
                assembly.read_manifest(manifest)
            self.assertIn("a.mp4", str(caught.exception))
            self.assertIn("b.mp4", str(caught.exception))

    def test_duration_and_size_limits_are_explicit(self):
        self.assertEqual(assembly.limits({}), (900, 1200, 500_000_000))
        with self.assertRaises(ValueError):
            assembly.verify_duration(899, 900, 1200, "Fixture")
        with self.assertRaises(ValueError):
            assembly.verify_duration(1201, 900, 1200, "Fixture")
        with self.assertRaises(ValueError):
            assembly.limits({}, minimum=1200, maximum=900)


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        for path, data in {
            "README.md": "Project", "requirements-lock.txt": "fastapi==0.1", "Final_Presentation_Template.pptx": "template fixture", "app/main.py": "# App", "app/.env": "private",
            "data/private.jpg": "dataset", ".venv/private.py": "environment",
            "presentation/recordings/person.mp4": "private footage",
            "presentation/narration.json": "[]", "results/summary.csv": "score\n1\n",
            "presentation/.build/temporary.json": "intermediate", "presentation/final-preview/page.png": "preview",
            "presentation/template-preview/page.png": "preview",
            "results/per_image_predictions.csv": "large dump", ".git/config": "private",
        }.items():
            destination = self.root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(data)

    def tearDown(self):
        self.directory.cleanup()

    def test_sources_exclude_data_environment_and_private_recordings(self):
        names = {path.relative_to(self.root).as_posix() for path in packaging.source_files(self.root)}
        self.assertIn("app/main.py", names)
        self.assertIn("requirements-lock.txt", names)
        self.assertIn("Final_Presentation_Template.pptx", names)
        self.assertIn("results/summary.csv", names)
        self.assertNotIn("presentation/recordings/person.mp4", names)
        self.assertFalse(any(".env" in name or name.startswith("data/") or ".git/" in name for name in names))
        self.assertNotIn("results/per_image_predictions.csv", names)
        self.assertFalse(any(".build/" in name or "-preview/" in name for name in names))

    def test_benchmark_prediction_dumps_are_explicit_opt_in(self):
        names = {path.relative_to(self.root).as_posix() for path in packaging.source_files(self.root, include_benchmark_predictions=True)}
        self.assertIn("results/per_image_predictions.csv", names)

    def test_private_recordings_require_explicit_opt_in(self):
        names = {path.relative_to(self.root).as_posix() for path in packaging.source_files(self.root, True)}
        self.assertIn("presentation/recordings/person.mp4", names)

    def test_incomplete_submission_refuses_archive_by_default(self):
        output = self.root / "handoff.zip"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = packaging.main(["--root", str(self.root), "--output", str(output)])
        self.assertEqual(code, 2)
        self.assertFalse(output.exists())
        report = json.loads(output.with_suffix(".components.json").read_text())
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["missing_components"]), 5)

    def test_explicit_partial_handoff_has_status_and_hash_inventory(self):
        output = self.root / "handoff.zip"
        with contextlib.redirect_stdout(io.StringIO()):
            code = packaging.main(["--root", str(self.root), "--output", str(output), "--allow-incomplete"])
        self.assertEqual(code, 0)
        with zipfile.ZipFile(output) as archive:
            self.assertFalse(json.loads(archive.read("SUBMISSION_STATUS.json"))["complete"])
            inventory = json.loads(archive.read("FILE_MANIFEST.json"))
            self.assertEqual(len(inventory["source/app/main.py"]["sha256"]), 64)
            self.assertFalse(any("recordings/" in name for name in archive.namelist()))


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ffmpeg = assembly.find_ffmpeg()
        except ValueError as error:
            raise unittest.SkipTest(str(error))

    def test_actual_audio_video_assembly_preserves_media_and_verifies_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "fixture.mp4"
            assembly.run([self.ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                          "testsrc=size=320x240:rate=10:duration=1.2", "-f", "lavfi", "-i",
                          "sine=frequency=440:duration=1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-shortest", str(clip)])
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"recording_directory": ".", "segments": [{"file": clip.name}],
                                             "rubric": {"minimum_seconds": 1, "maximum_seconds": 3,
                                                        "maximum_bytes": 2_000_000}}))
            output = root / "assembled.mp4"
            with contextlib.redirect_stdout(io.StringIO()):
                code = assembly.main(["--manifest", str(manifest), "--output", str(output), "--ffmpeg", self.ffmpeg])
            self.assertEqual(code, 0)
            evidence = json.loads(output.with_suffix(".verification.json").read_text())
            self.assertTrue(evidence["passed_media_checks"])
            final = assembly.probe(output, self.ffmpeg)
            self.assertTrue(final["has_audio"])
            self.assertEqual((final["width"], final["height"]), (1280, 720))
            self.assertLessEqual(output.stat().st_size, 2_000_000)

    def test_silent_clip_is_rejected_instead_of_substituting_narration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "silent.mp4"
            assembly.run([self.ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                          "color=size=320x240:duration=1", "-c:v", "libx264", str(clip)])
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"recording_directory": ".", "segments": [{"file": clip.name}]}))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                code = assembly.main(["--manifest", str(manifest), "--check-only", "--ffmpeg", self.ffmpeg])
            self.assertEqual(code, 1)
            self.assertIn("no narration/audio", errors.getvalue())


class ScreenshotDemoTests(unittest.TestCase):
    def test_real_mode_requires_actual_model_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"mode": "real_model", "frames": [{"image": "missing.png", "caption": "Test"}]}))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                code = rendering.main(["--manifest", str(manifest), "--output", str(root / "demo.mp4")])
            self.assertEqual(code, 1)
            self.assertIn("evidence_file", errors.getvalue())

    def test_demo_asset_is_explicitly_silent_and_placeholder(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cv2.imwrite(str(root / "synthetic_ui_fixture.png"), np.full((100, 200, 3), 220, dtype=np.uint8))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"mode": "demo", "frames": [{
                "image": "synthetic_ui_fixture.png", "caption": "Synthetic test fixture", "seconds": .2,
            }]}))
            output = root / "demo.mp4"
            with contextlib.redirect_stdout(io.StringIO()):
                code = rendering.main(["--manifest", str(manifest), "--output", str(output), "--fps", "5"])
            self.assertEqual(code, 0)
            evidence = json.loads(output.with_suffix(".verification.json").read_text())
            self.assertEqual(evidence["mode"], "demo")
            self.assertTrue(evidence["silent"])
            self.assertEqual(evidence["asset_kind"], "captioned_screenshot_demo_only")


if __name__ == "__main__":
    unittest.main()
