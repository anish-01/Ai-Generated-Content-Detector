"""Video pooling and leakage checks use synthetic scores, not benchmark data."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.video import pool_scores
from scripts.evaluate_video import check_selection, collect_scores, compare, main, read_manifest


class PoolingTests(unittest.TestCase):
    def test_mean_and_topk_have_distinct_semantics(self):
        self.assertAlmostEqual(pool_scores([.1, .2, .9]), .4)
        self.assertAlmostEqual(pool_scores([.1, .2, .9], "topk", 2), .55)

    def test_k_larger_than_available_uses_all(self):
        self.assertEqual(pool_scores([.2, .8], "topk", 30), .5)

    def test_invalid_scores_and_configuration_rejected(self):
        for values in ([], [float("nan")], [float("inf")], [-.1], [1.1]):
            with self.assertRaises(ValueError):
                pool_scores(values)
        for k in (0, 31, True, 1.5):
            with self.assertRaises(ValueError):
                pool_scores([.5], "topk", k)
        with self.assertRaises(ValueError):
            pool_scores([.5], "maximum")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.manifest = self.root / "frames.csv"
        self.rows = [
            {"video_id": "val-real", "source_video": "a", "label": "0", "split": "val", "p_fake": ".1"},
            {"video_id": "val-real", "source_video": "a", "label": "0", "split": "val", "p_fake": ".2"},
            {"video_id": "val-fake", "source_video": "b", "label": "1", "split": "val", "p_fake": ".8"},
            {"video_id": "val-fake", "source_video": "b", "label": "1", "split": "val", "p_fake": ".9"},
            {"video_id": "test-real", "source_video": "c", "label": "0", "split": "test", "p_fake": ".2"},
            {"video_id": "test-fake", "source_video": "d", "label": "1", "split": "test", "p_fake": ".7"},
        ]
        self.write_rows()

    def tearDown(self):
        self.directory.cleanup()

    def write_rows(self):
        with self.manifest.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_scores_group_by_video_not_frame(self):
        videos = collect_scores(read_manifest(self.manifest, "val"), self.root)
        summary, predictions = compare(videos, top_k=1)
        self.assertEqual(len(videos), 2)
        self.assertTrue(all(row["videos"] == 2 for row in summary))
        self.assertEqual(len(predictions), 4)
        self.assertEqual(summary[0]["accuracy"], 1.)

    def test_source_leakage_between_splits_rejected(self):
        self.rows[-1]["source_video"] = "a"
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "crosses split"):
            read_manifest(self.manifest, "val")

    def test_source_identity_is_required(self):
        self.rows[0]["source_video"] = ""
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "source_video"):
            read_manifest(self.manifest, "val")

    def test_conflicting_video_labels_rejected(self):
        self.rows[1]["label"] = "1"
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "conflicting"):
            read_manifest(self.manifest, "val")

    def test_both_classes_required(self):
        with self.assertRaisesRegex(ValueError, "both real and fake"):
            collect_scores(self.rows[:2], self.root)

    def test_test_data_cannot_select_method(self):
        with self.assertRaises(SystemExit):
            main(["--manifest", str(self.manifest), "--split", "test", "--select"])

    def test_selection_checks_source_overlap_and_provenance(self):
        selection = {"selected_on": "val", "method": "mean", "validation_sources": ["a", "b"]}
        check_selection(selection, self.rows[-2:])
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_selection(selection, self.rows[:2])
        selection["selected_on"] = "test"
        with self.assertRaisesRegex(ValueError, "validation"):
            check_selection(selection, self.rows[-2:])

    def test_validation_selection_then_frozen_test_evaluation(self):
        val_output = self.root / "val"
        main(["--manifest", str(self.manifest), "--split", "val", "--select", "--top-k", "1",
              "--score-model-id", "synthetic-test-model", "--results-dir", str(val_output)])
        selection = val_output / "selection.json"
        self.assertEqual(json.loads(selection.read_text())["selected_on"], "val")
        self.assertEqual(json.loads(selection.read_text())["top_k"], 1)
        test_output = self.root / "test"
        main(["--manifest", str(self.manifest), "--split", "test", "--selection", str(selection),
              "--score-model-id", "synthetic-test-model", "--results-dir", str(test_output)])
        self.assertTrue((test_output / "summary.csv").is_file())
        self.assertEqual(json.loads((test_output / "metadata.json").read_text())["split"], "test")
        with (test_output / "summary.csv").open() as handle:
            topk_row = next(row for row in csv.DictReader(handle) if row["method"] == "topk")
        self.assertEqual(topk_row["top_k"], "1")
        with self.assertRaisesRegex(ValueError, "same model"):
            main(["--manifest", str(self.manifest), "--split", "test", "--selection", str(selection),
                  "--score-model-id", "different-model", "--results-dir", str(self.root / "bad")])


if __name__ == "__main__":
    unittest.main()
