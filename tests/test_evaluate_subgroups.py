"""Tests for scripts/evaluate_subgroups.py (issue #22).

    python -m unittest tests.test_evaluate_subgroups -v

AuditTest / StatsTest / PredictionsTest use small synthetic manifests and
predictions; their numbers only check the code. RealDataTest checks the real
manifests and saved results and is skipped for anything not present locally.
"""

import csv
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("evaluate_subgroups",
                                               ROOT / "scripts" / "evaluate_subgroups.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

TEST_CSV = ROOT / "splits" / "test.csv"
PREDICTIONS = ROOT / "results" / "in_distribution_predictions.csv"
SUMMARY = ROOT / "results" / "in_distribution_evaluation.csv"
SUBGROUP_CSV = ROOT / "results" / "subgroup_accuracy.csv"
MANIFEST_FIELDS = ["image_path", "label", "source_dataset", "generator", "split", "source_id", "md5"]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_detects_demographic_columns(self):
        cols = ["image_path", "label", "Gender", "age_group", "skin-tone", "fitzpatrick", "race"]
        self.assertEqual(sg.demographic_columns(cols),
                         ["Gender", "age_group", "skin-tone", "fitzpatrick", "race"])

    def test_ignores_non_demographic_columns(self):
        # 'image', 'stage', 'source' contain 'age'/'race' substrings but aren't demographic tokens
        cols = MANIFEST_FIELDS + ["image", "stage", "trace_id", "page", "usage"]
        self.assertEqual(sg.demographic_columns(cols), [])

    def test_audit_manifest_without_labels(self):
        p = self.tmp / "m.csv"
        write_csv(p, MANIFEST_FIELDS, [{"image_path": "a.png", "label": 0, "source_dataset": "cifake",
                                        "generator": "cifake", "split": "test", "source_id": "a",
                                        "md5": "x"}])
        a = sg.audit_manifest(p)
        self.assertTrue(a["present"])
        self.assertEqual(a["rows"], 1)
        self.assertEqual(a["demographic_columns"], "")
        self.assertEqual(a["face_rows"], 0)

    def test_audit_manifest_with_labels_and_faces(self):
        p = self.tmp / "m.csv"
        write_csv(p, MANIFEST_FIELDS + ["gender"],
                  [{"image_path": "data/ffpp/real/youtube/000/000_f0000.png", "label": 0,
                    "source_dataset": "ffpp", "generator": "youtube", "split": "test",
                    "source_id": "000", "md5": "x", "gender": "unknown"}])
        a = sg.audit_manifest(p)
        self.assertEqual(a["demographic_columns"], "gender")
        self.assertEqual(a["face_rows"], 1)

    def test_missing_manifest_is_reported_not_raised(self):
        a = sg.audit_manifest(self.tmp / "nope.csv")
        self.assertFalse(a["present"])
        self.assertIn("not present", a["notes"])


class StatsTest(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = sg.wilson_ci(37, 37)
        self.assertAlmostEqual(lo, 0.905942, places=5)
        self.assertEqual(hi, 1.0)
        lo, hi = sg.wilson_ci(50, 100)
        self.assertAlmostEqual(lo, 0.403832, places=5)
        self.assertAlmostEqual(hi, 0.596168, places=5)

    def test_wilson_empty(self):
        self.assertTrue(all(np.isnan(sg.wilson_ci(0, 0))))

    def test_group_stats_per_class_rates(self):
        y = [0, 0, 0, 0, 1, 1, 1, 1]
        yhat = [0, 0, 0, 1, 1, 1, 0, 0]
        p = [0.1, 0.2, 0.3, 0.6, 0.9, 0.8, 0.4, 0.45]
        s = sg.group_stats(y, yhat, p, overall_acc=0.5)
        self.assertEqual((s["n"], s["n_real"], s["n_fake"], s["n_correct"]), (8, 4, 4, 5))
        self.assertAlmostEqual(s["accuracy"], 5 / 8)
        self.assertAlmostEqual(s["false_positive_rate"], 0.25)
        self.assertAlmostEqual(s["real_accuracy"], 0.75)
        self.assertAlmostEqual(s["fake_recall"], 0.5)
        self.assertAlmostEqual(s["diff_vs_overall_pp"], 12.5)
        self.assertIsInstance(s["roc_auc"], float)
        self.assertTrue(s["small_group"])

    def test_single_class_group_has_no_auc(self):
        s = sg.group_stats([0, 0, 0], [0, 0, 1], [0.1, 0.2, 0.7], overall_acc=0.9)
        self.assertEqual(s["roc_auc"], "")
        self.assertEqual(s["fake_recall"], "")
        self.assertAlmostEqual(s["false_positive_rate"], 1 / 3)

    def test_small_group_rule(self):
        n = 37  # perfect accuracy with n=37 has CI half-width < 5 pp but is still small
        self.assertTrue(sg.group_stats([1] * n, [1] * n, [0.9] * n, 1.0)["small_group"])
        n = 4000
        y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
        self.assertFalse(sg.group_stats(y, y, y * 0.8 + 0.1, 1.0)["small_group"])

    def test_subgroup_table_partitions_rows(self):
        rows = [{"label": l, "source_dataset": d, "generator": g}
                for d, g in [("a", "x"), ("b", "y")] for l in (0, 1) for _ in range(5)]
        y = np.array([r["label"] for r in rows])
        yhat = y.copy()
        yhat[0] = 1  # one real image from a/x flagged as fake
        p = np.where(yhat == 1, 0.9, 0.1)
        t = sg.subgroup_table("m", rows, y, yhat, p, "fp")
        by = {(r["grouping"], r["group"]): r for r in t}
        self.assertEqual(by[("overall", "all")]["n"], 20)
        self.assertEqual(by[("source", "a/x")]["n"] + by[("source", "b/y")]["n"], 20)
        self.assertAlmostEqual(by[("source", "a/x")]["accuracy"], 0.9)
        self.assertAlmostEqual(by[("source_x_class", "a/x/real")]["false_positive_rate"], 0.2)
        self.assertEqual(by[("class", "fake")]["fake_recall"], 1.0)


class PredictionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rows = [{"path": str(ROOT / f"img{i}.png"), "label": i % 2} for i in range(4)]
        self.pred = self.tmp / "pred.csv"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, rows):
        write_csv(self.pred, ["image_path", "model", "label", "pred_label", "p_fake"], rows)

    def _ok_rows(self):
        return [{"image_path": f"img{i}.png", "model": "m", "label": i % 2, "pred_label": i % 2,
                 "p_fake": 0.9 if i % 2 else 0.1} for i in range(4)]

    def test_aligned_to_manifest_order(self):
        self._write(list(reversed(self._ok_rows())))
        y, yhat, p = sg.load_predictions(self.pred, "m", self.rows)
        self.assertEqual(y.tolist(), [0, 1, 0, 1])
        self.assertEqual(yhat.tolist(), [0, 1, 0, 1])

    def test_missing_prediction_raises(self):
        self._write(self._ok_rows()[:3])
        with self.assertRaisesRegex(ValueError, "1 missing"):
            sg.load_predictions(self.pred, "m", self.rows)

    def test_label_mismatch_raises(self):
        r = self._ok_rows()
        r[0]["label"] = 1
        self._write(r)
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            sg.load_predictions(self.pred, "m", self.rows)

    def test_unknown_model_raises(self):
        self._write(self._ok_rows())
        with self.assertRaisesRegex(ValueError, "no predictions"):
            sg.load_predictions(self.pred, "other", self.rows)


class RealDataTest(unittest.TestCase):
    @unittest.skipUnless(TEST_CSV.exists(), "splits/ not present")
    def test_real_manifests_have_no_demographic_labels_or_faces(self):
        audit = sg.audit_labels(sg.DEFAULT_MANIFESTS)
        for a in audit:
            if a["present"]:
                self.assertEqual(a["demographic_columns"], "", a["manifest"])
                self.assertEqual(a["face_rows"], 0, a["manifest"])

    @unittest.skipUnless(TEST_CSV.exists() and PREDICTIONS.exists() and SUMMARY.exists(),
                         "test manifest or issue #13 results not present")
    def test_saved_predictions_reproduce_issue13(self):
        rows = sg.ev.load_test_rows(TEST_CSV, check_files=False)
        saved = sg.saved_summary(SUMMARY, "resnet50")
        self.assertEqual(saved["test_fingerprint"], sg.ev.rows_fingerprint(rows))
        y, yhat, p = sg.load_predictions(PREDICTIONS, "resnet50", rows)
        m = sg.ev.compute_metrics(y, p, yhat)
        self.assertAlmostEqual(m["accuracy"], float(saved["accuracy"]), places=6)
        self.assertAlmostEqual(m["roc_auc"], float(saved["roc_auc"]), places=6)

    @unittest.skipUnless(SUBGROUP_CSV.exists(), "results/subgroup_accuracy.csv not present")
    def test_saved_subgroup_table_is_consistent(self):
        with open(SUBGROUP_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        for model in {r["model"] for r in rows}:
            mine = [r for r in rows if r["model"] == model]
            overall = next(r for r in mine if r["grouping"] == "overall")
            for grouping in ("source", "class", "source_x_class"):
                part = [r for r in mine if r["grouping"] == grouping]
                self.assertEqual(sum(int(r["n"]) for r in part), int(overall["n"]), grouping)
                self.assertEqual(sum(int(r["n_correct"]) for r in part),
                                 int(overall["n_correct"]), grouping)
            for r in mine:
                self.assertAlmostEqual(float(r["accuracy"]), int(r["n_correct"]) / int(r["n"]), places=6)


if __name__ == "__main__":
    unittest.main()
